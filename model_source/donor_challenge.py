"""Independent background distributions for each probe and memory entry.
No statistics across held requests. Only donor products provide contrasts.
Read just the three reference reviews of a memory entry in each condition."""
import time,sys
import numpy as np
import torch
from whole_route import (Inputs,train,fixed,score,FIT,R,SLOTS,V,sha,save,commit,
                         design,pace,threadpool_limits)
from whole_bank import manifest
from whole_nested import path as nested,evidence as signed

D=R/'donor_challenge'
D.mkdir(exist_ok=True)
N=1920
K=10
def datafile(v):return D/(v+'.npz')
def sources(v):return [sha(FIT),*manifest(),*[sha(nested(i,u,v)) for i in range(4) for u in range(8)]]

def leaders(p,k,s):
    return np.argsort(-np.where(k,s,-np.inf),axis=1,kind='stable')[:,:K]

def pool(v):
    keys=[]
    for i in range(4):
        for u in range(8):
            a=np.load(nested(i,u,v))
            assert a['inputs'].tolist()==signed(i,u,v)
            t=leaders(a['p'],a['k'],a['s'])
            assert np.take_along_axis(a['k'],t,1).all()
            keys.append(a['q'][:,None].astype('i8')*50000+np.take_along_axis(a['p'],t,1))
    return np.unique(np.vstack(keys))

def subset(side,ix):return tuple(x[ix] for x in side)

@torch.inference_mode()
def matrix(net,left,right,invert=False):
    n=len(right[0] if invert else left[0])
    blocks=[]
    for j in range(0,n,64):
        sl=slice(j,j+64)
        if invert:
            z,_=score(net,left,subset(right,sl))
            z=z.transpose(1,2)
        else:z,_=score(net,subset(left,sl),right)
        blocks.append(z[[0,2]].transpose(0,1).contiguous())
    return torch.cat(blocks,0)

@torch.inference_mode()
def pairs(net,left,right,qi,ri):
    blocks=[]
    for j in range(0,len(qi),96):
        sl=slice(j,j+96)
        z,bad=score(net,subset(left,qi[sl]),subset(right,ri[sl]))
        assert not bad.diagonal().any()
        blocks.append(z[[0,2]].diagonal(dim1=1,dim2=2).T)
    return torch.cat(blocks)

def summarize(a,b,t):
    # Fixed number of comparison items for every request. Log mean
    # exponentials, upper quantiles and signed residuals in each direction.
    n=a.shape[2]
    norm=lambda x:x.logsumexp(2)-np.log(n-n//N)
    hi=lambda x:x.topk(12,dim=2).values.mean(2)
    l,r=norm(a),norm(b)
    u,w=hi(a),hi(b)
    # Agreement from similarity to the same external *training* examples.
    # Remove a potentially large common log scale before comparison.
    coll=norm(a+b)-l-r
    peak=norm((a+b)*.5)-(l+r)*.5
    return torch.stack([t-l,t-r,t-u,t-w,t-.5*(u+w),coll,peak,t-coll,
                        t-a.amax(2),t-b.amax(2)],2).flatten(1)

@torch.inference_mode()
def build(data,net,v,keys,universe=None):
    g,f,tr,b,h=design()
    l,r=SLOTS[v]
    assert len(set(l+r))==5
    donors=np.random.default_rng(83206).permutation(data.train)
    assert len(donors)==N*2 and not np.isin(g[donors],g[tr]).any()
    inverse=np.full(50000,-1,'i')
    base=np.flatnonzero(f<3)
    inverse[g[base]]=base
    q,qi=np.unique(keys//50000,return_inverse=True)
    mem,ri=np.unique(inverse[keys%50000],return_inverse=True)
    assert (mem>=0).all()
    if universe is None:assert np.array_equal(q,tr)
    else:assert np.isin(q,tr).all()
    left=data.side(q,l)
    right=data.side(mem,r)
    dleft=data.side(donors,l)
    dright=data.side(donors,r)
    # The probe has no donor membership. Exclude a reference's own donor
    # counterpart, if any. Equalise counts within each half at 1919 via a
    # deterministic independent deletion. No missing indicator enters fit.
    a=matrix(net,left,dright)
    m=matrix(net,dleft,right,True)
    assert a.shape==(len(q),2,2*N) and m.shape==(len(mem),2,2*N)
    assert a.min()>-1e4 and m.min()>-1e4
    t=pairs(net,left,right,qi,ri)
    group=mem if universe is None else np.unique(inverse[universe%50000])
    index=np.searchsorted(group,mem)
    assert np.array_equal(group[index],mem)
    drop=np.random.default_rng(93031).integers(0,N,(len(group),2))[index]
    for j in range(2):
        u,z=np.where(mem[:,None]==donors[None,j*N:(j+1)*N])
        drop[u,j]=z
        assert np.all(donors[j*N+drop[:,j]][u]==mem[u])
        assert np.all((mem[:,None]!=donors[None,j*N:(j+1)*N])|
                      (np.arange(N)[None]==drop[:,j,None]))
    clouds=[]
    for start in range(0,len(keys),256):
        cut=slice(start,start+256)
        x=a[qi[cut]]
        y=m[ri[cut]]
        ix=torch.as_tensor(drop[ri[cut]]+np.array([0,N]),device='cuda')
        ix=ix[:,None].expand(-1,2,-1)
        x.scatter_(2,ix,-1.e6)
        y.scatter_(2,ix,-1.e6)
        # Common masking in both directions also prevents a collision
        # with the reference's own donor when the profiles are compared.
        z=torch.stack([summarize(x[:,:,sl],y[:,:,sl],t[cut])
                      for sl in [slice(None),slice(0,N),slice(N,None)]])
        clouds.append(z.cpu().numpy())
    raw=t.cpu().numpy()
    out=np.concatenate(clouds,1)
    assert np.isfinite(out).all()
    return raw,out

def run(replay):
    data=Inputs()
    train(data)
    net=fixed()
    for v in V:
        dest=datafile(v)
        keys=pool(v)
        sig=sources(v)
        if dest.exists():
            a=np.load(dest)
            assert np.array_equal(keys,a['keys']) and sig==a['inputs'].tolist()
            if not replay:continue
        t=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        raw,out=build(data,net,v,keys)
        if dest.exists():
            np.testing.assert_allclose(raw,a['raw'],atol=1e-5)
            np.testing.assert_allclose(out,a['cloud'],atol=1e-5)
        else:
            assert not replay
            save(dest,keys=keys,raw=raw,cloud=out,inputs=sig,commit=commit(),
                 seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20)
        print(v,len(keys),'pairs',round(time.perf_counter()-t,1),'s',flush=True)
        pace()

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--replay' in sys.argv)

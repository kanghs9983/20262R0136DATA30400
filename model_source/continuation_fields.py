"""Candidate-independent head-space projection and matched text controls.
The projection is fitted anew inside each five-review query, without a
catalog item, candidate label, reference review or another request."""
import time
import numpy as np
import torch
from continuation_embed import D,BRIDGE,unpack,design,load,path,CHUNK,save,sha,commit,threadpool_limits
from scope_trial import matrix,subtract
from graph_inputs import CAT,origin,read
from duel_relay_words import EDGES
from local_postings import N

CACHE=D/'fields.npz'
def sources():
    return [sha(EDGES),*origin(),*[sha(path(i)) for i in range(0,22187,CHUNK)]]

def project():
    q,who,n,x,sec,peak=load()
    g,f,tr,_,_=design()
    assert np.array_equal(q,tr)
    a=read()[0]
    donor=np.flatnonzero(f==0)
    assert not np.intersect1d(g[tr],g[donor]).size
    center=a[donor].mean((0,1))
    unit=lambda z:z/np.linalg.norm(z,axis=-1,keepdims=True).clip(1.e-7)
    h=unit(a[tr]-center)
    weights=np.bincount(who,n,minlength=len(tr)*5).reshape(-1,5)
    # A long review still contributes one vector. Combining segments
    # uses its own token counts, never a length-based global weight.
    buf=np.zeros((len(tr)*5,1024),'f')
    start=np.flatnonzero(np.r_[True,np.diff(who)!=0])
    buf[who[start]]=np.add.reduceat(unit(x-center)*n.astype('f')[:,None],start,axis=0)
    suffix=unit(buf.reshape(h.shape))
    def split(t,h):
        gram=h@h.transpose(0,2,1)
        d=t@h.transpose(0,2,1)
        coeff=d@np.linalg.pinv(gram,rcond=1e-6,hermitian=True)
        return t-coeff@h
    # Use float64 for nearly repeated heads. A duplicate review does
    # not create a second independent dimension.
    residual=split(suffix.astype('d'),h.astype('d')).astype('f')
    leakage=np.max(np.abs(residual@h.transpose(0,2,1)))
    assert leakage<.002
    assert not suffix[weights==0].any() and not residual[weights==0].any()
    perm=[2,0,4,1,3]
    np.testing.assert_allclose(split(suffix[:16].astype('d'),h[:16,perm].astype('d')),residual[:16],atol=2e-6)
    np.testing.assert_allclose(split(h[:16].astype('d'),h[:16].astype('d')),0,atol=1e-5)
    return tr,weights,h,suffix,residual,float(leakage),sec,peak

def lexical(keys):
    ptr,w=unpack('review')
    query=matrix(ptr[::5],w)
    tokens=np.load(BRIDGE/'tokens.npz')['x'][:,3:].reshape(N,-1)
    live=tokens>103
    front=matrix(np.r_[0,live.sum(1).cumsum()],tokens[live])
    only=subtract(query,front)
    assert front.multiply(only).nnz==0
    out=np.empty((len(keys),4),'f')
    rows,p=np.divmod(keys,50000)
    for i,names in enumerate([('title',),('store','description','features')]):
        doc=sum(matrix(*unpack(n)) for n in names).tocsr()
        doc.data.fill(1)
        idf=np.log(50001/(doc.getnnz(axis=0)+1)).astype('f')
        doc=doc.multiply(idf**2).tocsr()
        for j in range(0,len(keys),8192):
            sl=slice(j,j+8192)
            d=doc[p[sl]]
            for t,r in enumerate([front,only]):
                out[sl,2*i+t]=np.log1p(np.asarray(d.multiply(r[rows[sl]]).sum(axis=1)).ravel())
    return out

def run():
    if CACHE.exists():
        assert np.load(CACHE)['proof'].tolist()==sources()
        return
    t=time.perf_counter()
    tr,count,h,suffix,resid,leak,sec,peak=project()
    keys=np.load(EDGES)['keys']
    assert np.all(np.diff(keys)>0) and np.array_equal(np.unique(keys//50000),tr)
    print('orthogonality',leak,'pairs',len(keys),flush=True)
    lex=lexical(keys)
    torch.cuda.reset_peak_memory_stats()
    a=torch.tensor(np.load(CAT),device='cuda').float()
    vectors=torch.tensor(np.concatenate((h,suffix,resid),axis=1),device='cuda')
    loc=np.searchsorted(keys,tr[:,None].astype('int64')*50000+np.array([0,50000]))
    dense=np.empty((len(keys),3,5,2),'f')
    for j in range(0,len(tr),64):
        l,r=loc[j:j+64].T
        mask=np.arange((r-l).max())[None,:]<(r-l)[:,None]
        p=np.zeros(mask.shape,'i')
        p[mask]=keys[l[0]:r[-1]]%50000
        bank=a[torch.as_tensor(p,device='cuda').long()]
        v=bank.flatten(1,2)@vectors[j:j+64].transpose(1,2)
        dense[l[0]:r[-1]]=v.reshape(len(l),-1,2,3,5).transpose(2,3).transpose(3,4).cpu().numpy()[mask]
        del bank
    assert np.isfinite(dense).all() and np.isfinite(lex).all()
    elapsed=time.perf_counter()-t
    save(CACHE,proof=sources(),commit=commit(),q=tr,count=count.astype('i'),keys=keys,
         lexical=lex,dense=dense,leak=leak,seconds=sec+elapsed,encoding=sec,
         peak=max(peak,torch.cuda.max_memory_allocated()/2**20))
    print('feature time',round(elapsed,1),'encoding',round(sec,1),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

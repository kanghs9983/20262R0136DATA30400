"""Locked 300-way transfer on training products. No refitting or selection.
Score the full graph first, then compare the same scores under two role rules.
"""
import subprocess,time
import numpy as np
from scipy.special import logsumexp
import torch
from paired_fit import Paired,LOCK as GLOCK,ROOT as HEAD,Comparison,design,predict,preserve,CAT
from graph_full import ROOT,SOURCE,ADDED,proof,sha,save,threadpool_limits,R
from open_proof import read
from graph_tournament import D
from setwise_train import pace

OLD=R/'open_competition'
FILE=ROOT/'locked.npz'
TAGS=['sibling_map','full','seats','joint']
CORES=['reader','sampled']
PRIMARY='sampled'

def weights(i):return HEAD/f'pooled_{i}.pt'

def sources():
    return [sha(f) for f in (ADDED,GLOCK,OLD/'orders.npz',OLD/'trained.npz')]+[
        sha(OLD/f'{name}{i}.npz') for name in CORES for i in range(4)]+[
        sha(weights(i)) for i in range(4)]

def base(i,q,p):
    g,_,tr,b,_=design()
    a=np.load(OLD/f'reader{i}.npz')
    z=np.load(OLD/f'sampled{i}.npz')
    raw=np.load(D/f'sibling_map{i}.npz')
    assert a['model']==raw['model']==sha(D/f'sibling_map{i}.pt')
    assert z['model']==sha(OLD/f'sampled{i}.pt')
    assert np.array_equal(q,a['q']) and np.array_equal(q,z['ev']) and np.array_equal(q,raw['ev'])
    assert np.array_equal(p,a['p']) and np.array_equal(p,z['p'])
    assert np.array_equal(np.unique(q),tr[b[tr]==i])
    for m in [z,raw]:
        assert not np.intersect1d(g[m['q']],g[q]).size
    return [a['logits'],z['scores']]

def graph():
    rd=Paired()
    a=np.load(ADDED)
    assert a['proof'].tolist()==proof()
    old=np.load(GLOCK)
    assert old['hashes'].tolist()==rd.proof()
    keys=np.r_[rd.keys,a['keys']]
    order=np.argsort(keys)
    rd.keys=keys[order]
    rd.x=np.concatenate([rd.x,a['x']])[order]
    assert (np.diff(rd.keys)>0).all()
    rd.catalog=torch.from_numpy(np.load(CAT)).cuda()
    return rd

def common_mass(z,k,now):
    # Pooling was conditional on cold choice. Remove its unidentified
    # intercept. The group log normalizer is anchored to the full reader.
    assert np.array_equal(z[k],now[k])
    assert (~k).any(1).all()
    def mass(x):return logsumexp(np.where(k,-np.inf,x.astype(float)),axis=1,keepdims=True)
    out=np.where(k,z,now+(mass(z)-mass(now)))
    np.testing.assert_allclose(mass(z),mass(out),atol=1.e-5)
    return out

def run():
    if FILE.exists():return
    rd=graph()
    origin=np.load(SOURCE)
    q,p,k=[origin[t] for t in ['q','p','k']]
    a=np.load(OLD/'orders.npz')
    r=np.load(OLD/'trained.npz')
    assert sha(OLD/'orders.npz')==read(OLD/'results.json')['lock']
    assert sha(OLD/'trained.npz')==read(OLD/'trained_result.json')['lock']
    assert np.array_equal(q,a['q']) and np.array_equal(q,np.load(GLOCK)['q'])
    g,f,tr,b,h=design()
    assert np.array_equal(q,np.tile(tr,2))
    assert np.intersect1d(g[q],np.load(R/'v257_local_index/layout.npz')['gold'][-4800:]).size==0
    orders=np.full((2,len(TAGS),len(q),300),-1,'i2')
    orders[:,0]=a['order'][0]
    orders[0,1]=a['order'][2]
    orders[1,1]=r['permutation']
    updated=np.full((2,len(q),300),np.nan,'f')
    sort=lambda x:np.argsort(-x,axis=1,kind='stable')
    timings=[]
    for i in range(4):
        ix=np.flatnonzero(b[q]==i)
        models=base(i,q[ix],p[ix])
        state=torch.load(weights(i),map_location='cpu',weights_only=True)
        net=Comparison(state['mu'],state['std'])
        net.load_state_dict(state)
        net.cuda().eval()
        t=time.perf_counter()
        for j,s in enumerate(models):
            assert np.array_equal(sort(s),orders[j,1,ix])
            for start in range(0,len(ix),128):
                sl=slice(start,start+128)
                rows=ix[sl]
                panel=rd.panel(q[rows],p[rows],k[rows],s[sl])
                updated[j,rows]=predict(net,panel,'graph_mlp')
                del panel
            z=updated[j,ix]
            orders[j,2,ix]=preserve(s,k[ix],z)
            orders[j,3,ix]=sort(common_mass(s,k[ix],z))
        timings.append(time.perf_counter()-t)
        print('fold',i,'sec',round(timings[-1],1),flush=True)
        pace()
    assert np.isfinite(updated).all()
    for o in orders.reshape(-1,len(q),300):
        assert (np.sort(o,axis=1)==np.arange(300)).all()
    save(FILE,orders=orders,q=q,raw=updated,sources=sources(),times=timings,
         peak=torch.cuda.max_memory_allocated()/2**20,cores=CORES,tags=TAGS,
         commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(3):run()

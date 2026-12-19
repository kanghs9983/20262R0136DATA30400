"""Offline CPU normalizers for v428 and v444. Estimate each candidate's
expected attraction to a random review group. Its own reviews are removed.
The normalization cohort is always the fit partition; no other eval row enters.
"""
import time
import numpy as np
from scipy.special import logsumexp
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from local_postings import N,DEV,OUT as L

ROOT=L.parent
C=ROOT/'v428_encoder'
B=ROOT/'v444_base'
OUT=ROOT/'v449_reverse'
OUT.mkdir(exist_ok=True)
TEMP=(.055,.048)
G=np.load(L/'layout.npz')['gold']
def bert_fit():
    import torch
    from semantic_views import Map
    from bert_contexts import load
    torch.set_num_threads(3)
    net=Map()
    net.load_state_dict(torch.load(B/'map.pt',map_location='cpu',weights_only=True)['model'])
    net.eval()
    # The reference normalizer needs only fit-side review representations.
    x=torch.from_numpy(load('review','vec')[:N*5])
    mu=x.mean(0,dtype=torch.float32)
    refs=[]
    with torch.inference_mode():
        for u in x.split(5*256):
            a=torch.nn.functional.normalize(u.float()-mu,dim=2)
            r=a.reshape(-1,5,2304)
            _,q,*_=net(torch.zeros((len(r),2,2304)),r)
            refs.append(q.numpy())
    return np.vstack(refs)
def prepare():
    for k,temp in enumerate(TEMP):
        path=OUT/f'channel{k}.npz'
        if path.exists():continue
        t=time.perf_counter()
        if k==0:
            r=np.load(C/'review_encoded.npz')['vec'].reshape(-1,5,160)
            ref=normalize(r[:N].mean(1))
            ev=normalize(r[N:].mean(1))
            docs=normalize(sum(np.load(C/(n+'_encoded.npz'))['vec'] for n in ['body','title']))
        else:
            g=np.load(B/'dense.npz')
            ev=g['q'].astype('f');docs=g['docs'].astype('f')
            ref=bert_fit()
        assert len(ref)==N and len(ev)==len(G)-N and np.isfinite(ref).all()
        np.testing.assert_allclose(np.linalg.norm(ref,axis=1),1.,atol=.001)
        inv=np.full(50000,-1,'i');inv[G[:N]]=np.arange(N)
        # Marginal likelihood estimated by exact integration over all *other* fit products.
        norm=[];typical=[]
        for j in range(0,50000,384):
            sl=slice(j,j+384)
            v=docs[sl]@ref.T
            keep=np.flatnonzero(inv[sl]>=0)
            v[keep,inv[sl][keep]]=-np.inf
            logz=logsumexp(v/temp,1)-np.log(N-(inv[sl]>=0).astype(int))
            norm.append(logz.astype('f'))
            typical.append(np.partition(v,-10,axis=1)[:,-10:].mean(1))
        price=np.concatenate(norm)
        assert np.isfinite(price).all()
        np.savez(path,docs=docs,q=ev,norm=price,local=np.concatenate(typical),seconds=time.perf_counter()-t)
        print('expected log demand',k,np.percentile(price,[10,50,90]).round(3).tolist(),round(time.perf_counter()-t,1),flush=True)
def rank():
    path=OUT/'both.npz'
    if path.exists():return
    t=time.perf_counter()
    source=[dict(np.load(OUT/f'channel{k}.npz')) for k in range(2)]
    order=[[],[]]
    for i in range(0,len(G)-N,96):
        s=0.;cost=0.
        for z,beta in zip(source,TEMP):
            s=s+z['q'][i:i+96]@z['docs'].T/beta
            cost=cost+z['norm'][None,:]
        for rows,val in zip(order,[s,s-cost]):
            idx=np.argpartition(-val,299,axis=1)[:,:300]
            scores=np.take_along_axis(val,idx,1)
            rows.append(np.take_along_axis(idx,np.argsort(-scores,1,kind='stable'),1).astype('i'))
    np.savez(path,forward=np.vstack(order[0]),ratio=np.vstack(order[1]),seconds=time.perf_counter()-t)
if __name__=='__main__':
    with threadpool_limits(3):
        prepare();rank()

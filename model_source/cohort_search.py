"""Product-omitted markets, using task-only catalog postings and v271 encoders.
Keep the 800 calibration products outside both encoder training and evaluation.
The historical 4000 are excluded. One 5-review market and paired disjoint slots.
"""
from pathlib import Path
import time
import numpy as np
import torch
from local_postings import OUT as LOCAL,N,DEV,matrix,field
from paired_vectors import DEST as VEC
from local_history import inputs,SLOTS

OUT=Path('outputs/v319_cohorts')
SOURCES=[[0,1,2,3,4],*SLOTS['main']]
WIDTH=300

@torch.inference_mode()
def run(history=False):
    OUT.mkdir(exist_ok=True)
    start=time.perf_counter()
    layout=np.load(LOCAL/'layout.npz')
    g=layout['gold']
    assert len(np.unique(g))==len(g)==N+DEV+4000
    if not (OUT/'dups.npy').exists():
        gold,_,h=inputs()
        assert np.array_equal(gold[:-1],g)
        # Drop within-product repeats and cross-product identical texts in the
        # synthetic paired comparison. No review strings or hashes are saved.
        _,inv,count=np.unique(h[:N+DEV].ravel(),return_inverse=True,return_counts=True)
        dup=(count[inv].reshape(-1,5)>1).any(1)
        np.save(OUT/'dups.npy',dup)
        print('paired exclusions',dup[:N].sum(),dup[N:].sum())
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(device,flush=True)
    fold=np.load(LOCAL/'crossfit.npz')['fold']
    rev=matrix('rev')[:(len(g) if history else N+DEV)*5]
    d=(field('title')+.65*field('store')+.45*field('body')).T.tocsr()
    assert d.shape[1]==50000
    wt=(np.log(50001/(layout['df']+.5))*(1-.60*layout['meta'][:,0])).astype('f')
    query=[]
    for slots in SOURCES:
        q=sum(rev[i::5] for i in slots).tocsr()
        q.data[:]=np.sqrt(q.data)*wt[q.indices]
        query.append(q)
    assert set(SOURCES[1]).isdisjoint(SOURCES[2])
    for k in ([4] if history else range(4)):
        path=OUT/f'market{k}.npz'
        if path.exists():continue
        start_k=time.perf_counter()
        z=np.load(VEC/f'vectors{k}.npz')
        ev=z['ev']
        if history:
            np.testing.assert_array_equal(ev,np.arange(N,len(g)))
            take=ev
        else:
            np.testing.assert_array_equal(ev,np.flatnonzero(fold==k))
            take=np.r_[np.arange(N,N+DEV),ev]
        assert not np.intersect1d(g[take],g[:N][fold!=k]).size
        doc=torch.from_numpy(z['docs']).to(device).float()
        vec=z['q'][take,:3].astype('f')
        store=dict(take=take,vec=vec)
        for j,q in enumerate(query):
            pools=[];scores=[]
            v=torch.from_numpy(vec[:,j]).to(device)
            for i in range(0,len(take),96):
                ix=take[i:i+96]
                den=v[i:i+96]@doc.T
                lex=torch.from_numpy((q[ix]@d).toarray()).to(device)
                a=den.topk(100,1).indices
                b=lex.topk(100,1).indices
                # Preserve both top hundreds, then fill on a joint signal.
                blend=den+.25*lex/lex.amax(1,keepdim=True).clamp(min=1.)
                blend.scatter_(1,a,2.);blend.scatter_(1,b,2.)
                p=blend.topk(WIDTH,1).indices
                pools.append(p.int().cpu().numpy())
                scores.append(torch.stack((den.gather(1,p),lex.gather(1,p)),2).cpu().numpy())
            store[f'p{j}']=np.vstack(pools)
            store[f's{j}']=np.vstack(scores)
            assert np.all(np.diff(np.sort(store[f'p{j}'],axis=1),axis=1)>0)
        np.savez(path,**store,seconds=time.perf_counter()-start_k,
                 gpu_mb=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else np.nan)
        print('market',k,len(ev),round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':run()

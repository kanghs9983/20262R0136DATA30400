"""Anonymous Colab transport. Only sorted within-list score excesses,
randomly reordered. No text, embeddings, keys, labels, scores across buyers,
model weights, or fold tags leave this machine."""
import time
import numpy as np
from deep_records import routes,sha,design,ROOT,provenance
from whole_nested import path,evidence,memory
from donor_seats import V
from deep_train import commit
from bridge_embed import save,R,threadpool_limits

D=R/'tail_likelihood'
D.mkdir(exist_ok=True)
PACK=D/'gaps.npy'
MAP=D/'local.npz'
GPU=D/'t4.npz'
CUT=20

def excess(s,k):
    parts=[]
    for mask in (k,~k):
        assert (mask.sum(1)>=CUT).all()
        x=-np.sort(-np.where(mask,s,-np.inf),1)[:,:CUT]
        parts.append(x[:,:-1]-x[:,-1:])
    return np.stack(parts,axis=1)
def folds():
    g,_,tr,b,h=design()
    for i in range(4):
        xs=[]
        for v in V:
            for u in range(8):
                if i==u//2:continue
                z=np.load(path(i,u,v))
                assert z['inputs'].tolist()==evidence(i,u,v)
                q,p,k,s=(z[t] for t in ('q','p','k','s'))
                a=np.load(memory(i,u,v))['bank']
                assert not np.isin(g[a],g[tr[b[tr]==i]]).any()
                assert np.array_equal(k,np.isin(p,g[a]))
                assert (h[q]==u).all()
                xs.append((q,p,k,s))
        yield str(i),*map(np.concatenate,zip(*xs))
    for n,q,p,k,s,_ in routes():yield n,q,p,k,s

def validate(x):
    assert x.ndim==2 and x.shape[1]==CUT-1 and x.dtype==np.float16
    assert np.isfinite(x).all() and 0<=x.min() and x.max()<200
    assert (np.diff(x,axis=1)<=0).all()
def run():
    t=time.perf_counter()
    bank={};counts=[]
    for name,q,p,k,s in folds():
        bank[name]=excess(s,k).astype('f2')
        counts.append(len(q))
    data=np.concatenate(list(bank.values())).reshape(-1,CUT-1)
    if MAP.exists():
        a=np.load(MAP)
        x=np.load(PACK,allow_pickle=False)
        validate(x)
        assert a['digest']==sha(PACK)
        np.testing.assert_array_equal(data,x[a['lookup']])
        return
    order=np.random.default_rng().permutation(len(data))
    x=data[order].copy()
    validate(x)
    assert not PACK.exists()
    np.save(PACK,x,allow_pickle=False)
    save(MAP,lookup=order.argsort(),names=list(bank),counts=counts,digest=sha(PACK),
         seconds=time.perf_counter()-t,commit=commit())
    print('anonymous numeric rows',len(x),x.shape[1],PACK.stat().st_size,flush=True)
if __name__=='__main__':
    with threadpool_limits(2):run()

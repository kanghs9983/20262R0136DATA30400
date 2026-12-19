"""One-sided partial conjunction over the full catalog, independent of labels.
Retain top-300 prefixes for each support size. For any monotone calibration
their union contains the top 300 of the pointwise maximum (up to ties)."""
import time,sys
from pathlib import Path
import numpy as np
import torch
from graph_inputs import CAT,origin,design,sha,save,threadpool_limits
from bridge_embed import read
from deep_train import commit,pace

D=Path('outputs/catalog_null')
D.mkdir(exist_ok=True)
CACHE=D/'maxima.npz'
PACKET=D/'corr.npy'
JOIN=D/'index.npz'
GPU=D/'curves.npz'
G=50000
K=300

def block(d,x):
    n=len(x)
    # Same calibrated customer ranks for all arms. No scores from other requests.
    raw=x.flatten(0,1)@d.T
    idx=raw.argsort(dim=1,descending=True,stable=True)
    ranks=torch.empty_like(raw).scatter_(1,idx,torch.arange(1,G+1,device=x.device).float()[None].expand_as(raw))
    r=ranks.reshape(n,5,G)
    c=torch.special.ndtri((r-.5)/G)
    corr=c@c.transpose(1,2)/G
    values=-((r-.5)/G).log()
    summed=values.sort(1,descending=True).values.cumsum(1)
    mx,items=summed.topk(K,2)
    return corr,mx,items

@torch.no_grad()
def run():
    if JOIN.exists():
        assert np.load(JOIN)['packet']==sha(PACKET)
        return
    t=time.perf_counter()
    if not CACHE.exists():
        receipt=origin()
        g,f,tr,b,h=design()
        obs=read()[0]
        center=obs[f[:len(obs)]==0].mean((0,1))
        x=torch.nn.functional.normalize(torch.from_numpy(obs[tr]-center).cuda(),dim=2)
        d=torch.nn.functional.normalize(torch.from_numpy(np.load(CAT).astype('f').mean(1)).cuda(),dim=1)
        del obs
        torch.backends.cuda.matmul.allow_tf32=False
        assert d.shape==(G,1024)
        batches=[]
        for j,r in enumerate(x.split(48)):
            corr,mx,items=block(d,r)
            batches.append((corr.cpu().numpy(),mx.cpu().numpy(),items.int().cpu().numpy().astype('u2')))
            if j%24==0:
                pace()
                print('catalog panels',j,round(time.perf_counter()-t,1),flush=True)
        corr,mx,items=map(np.concatenate,zip(*batches))
        assert np.isfinite(mx).all() and np.isfinite(corr).all() and items.max()<G
        assert np.all(np.diff(mx,axis=2)<=0)
        np.testing.assert_allclose(corr.diagonal(axis1=1,axis2=2),1.,atol=.0001)
        save(CACHE,q=tr,corr=corr,items=items,mx=mx,receipt=receipt,
             seconds=time.perf_counter()-t,commit=commit(),peak=torch.cuda.max_memory_allocated()/2**20)
    a=np.load(CACHE)
    corr=a['corr']
    rng=np.random.default_rng()
    order=rng.permutation(len(corr))
    k=rng.random(corr.shape[:2]).argsort(1)
    i,j=np.triu_indices(5,1)
    packet=np.round(corr[order[:,None],k[:,i],k[:,j]]*1000).astype('i2')
    assert packet.shape==(len(corr),10) and abs(packet).max()<=1000
    assert not PACKET.exists()
    np.save(PACKET,packet,allow_pickle=False)
    save(JOIN,source=sha(CACHE),packet=sha(PACKET),restore=order.argsort(),shuffle=k,
         commit=commit(),seconds=time.perf_counter()-t)
    print('prepared correlations',packet.shape,sha(PACKET)[:16],flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

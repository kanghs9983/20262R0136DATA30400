"""Frozen clock bins and event profiles for the two requested comparisons."""
import time
import numpy as np
import torch
import lightgbm as lgb
from torch.nn.functional import normalize
from threadpoolctl import threadpool_limits
from official_local_index import DIR,ARCH
from peer_signals import profile,features,neighbors
from blocked_neighbors import N,FOLD,FAMILY,OUT as NEIGH,DATE
from robust_trade import OUT as TRACE

OUT=DIR.parent/'v376_official'
def buckets(meta,era):
    t=meta[:,:,0]
    return np.stack([np.searchsorted(e,v).astype('i') for e,v in
         zip(era['bins'],[t.min(1),np.median(t,1),np.ptp(t,axis=1)])])

def context():
    mem=np.load(DIR/'memory.npz')
    src=np.load(FAMILY/'local.npz')
    assert np.array_equal(mem['g'],src['g'])
    q=mem['query']
    a=mem['m']
    assert np.array_equal(a[:len(mem['g'])],src['meta'])
    with np.load(DIR/'reviewhash.npz') as z:
        n=np.log1p(np.diff(z['indptr']).reshape(-1,5))
    vals=np.vstack([profile(src['meta']),profile(a[q],n)])
    assert len(vals)==len(a) and np.array_equal(q,np.arange(len(a)-len(q),len(a)))
    era=np.load(NEIGH/'era.npz')
    assert np.array_equal(buckets(a[:era['bucket'].shape[1]],era),era['bucket'])
    ids=mem['qids']
    return vals,src,ids,q,buckets(a[q],era)

@torch.inference_mode()
def run():
    file=OUT/'events.npz'
    if file.exists():return
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    start=time.perf_counter()
    meta,z,ids,q,b=context()
    put=lambda a:torch.as_tensor(a,device='cuda')
    signals=put(meta)
    g=put(z['g']);s=put(z['store'])
    doc,title=[put(z[k].astype('f')) for k in ('desc','title')]
    c=np.load(ARCH/'case.npz')
    assert np.array_equal(c['qids'],ids)
    p=put(c['items'].astype('int64'))
    peer=lgb.Booster(model_file=str(FAMILY/'v342_offset.txt'))
    dual=[]
    for mask in [FOLD<2,FOLD>=2]:
        r=put(np.flatnonzero(mask))
        link=neighbors(doc,title,s,g,r)
        x=torch.cat([features(p[i:i+128],put(q[i:i+128]),link,signals,r) for i in range(0,len(q),128)]).cpu().numpy()
        dual.append(peer.predict(x.reshape(-1,x.shape[2]),num_threads=3).reshape(p.shape))
        del link
    # Reconstitute the fixed neighborhood scores using the exact fit-time links.
    nn=put(np.load(NEIGH/'store4.npz')['neighbors'].astype('int64'))
    score=0.
    for mat in [normalize(doc),normalize(title)]:
        score=score+.5*torch.cat([(mat[ix,None]*mat[g[nn[ix]]]).sum(2)
                    for ix in torch.arange(len(mat),device='cuda').split(512)])
    score+=.18*((s[:,None]==s[g[nn]])&(s[:,None]>0))
    assert nn.max()<N and torch.isfinite(score).all() and np.isfinite(dual).all()
    # Check exact alignment on the historical slate using no labels.
    f=np.load(NEIGH/'store4.npz')
    q0=f['q'][:64]
    p0=np.load(NEIGH/'deep4.npz')['p'][:64]
    check=features(put(p0.astype('int64')),put(q0),(nn,score,None),signals,torch.arange(N,device='cuda'))
    np.testing.assert_allclose(check.cpu().numpy()[:,:,DATE],f['dates'][:64],atol=.001,rtol=.0001)
    np.savez(file,qids=ids,signal=meta,query=q,bucket=b,peer=dual,weight=score.cpu().numpy(),
             seconds=time.perf_counter()-start)
    print('event inputs verified',len(q),round(time.perf_counter()-start,1))
if __name__=='__main__':
    with threadpool_limits(3):run()

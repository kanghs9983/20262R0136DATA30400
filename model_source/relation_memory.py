"""Product-specific reference lists in a task-only, fold-specific donor bank.
Membership is not an input. Exclude any candidate's own reviews in both arms.
"""
import numpy as np
import torch
import time
from relation_probe import DIR,design,verified,embeddings,put,save,N,threadpool_limits
from nest_windows import pools,allowed
from bridge_embed import R

K=16
def target(omit):return DIR/('pool_' + ''.join(map(str,omit))+'.npz')
def check(omit,ids,perm,sim):
    g,f,tr,b,h=design()
    for a in [ids,perm]:
        assert a.shape==(50000,K) and np.isin(a,allowed(omit)).all()
        assert (np.diff(np.sort(a,1),axis=1)>0).all()
        assert not (g[a]==np.arange(50000)[:,None]).any()
    assert np.isfinite(sim).all() and (np.diff(sim,axis=1)<=0).all()
    assert not np.any(ids==perm)

def placebo(g,rows,ids):
    # A fixed derangement of whole five-review profiles; no held profiles
    # participate. Also remove self-edges introduced by the derangement.
    order=np.random.default_rng(304971).permutation(rows)
    move=np.full(len(g),-1,np.int32)
    move[order]=np.roll(order,1)
    perm=move[ids]
    i,j=np.where(g[perm]==np.arange(50000)[:,None])
    for a,c in zip(i,j):
        alt=order[:K+3]
        live=~np.isin(alt,perm[a])&(g[alt]!=a)&(alt!=ids[a,c])
        perm[a,c]=alt[live][0]
    return perm

@torch.inference_mode()
def build():
    if all(target(o).exists() for o in pools()):return
    verified()
    assert not np.load(R/'v319_cohorts/dups.npy')[:N].any()
    d,x,w=embeddings()
    g,f,tr,b,h=design()
    del x,w
    for omit in pools():
        dst=target(omit)
        if dst.exists():continue
        t=time.perf_counter()
        pool=allowed(omit)
        coords=put(g[pool]).long()
        bank=d[coords].T.contiguous()
        sims=[];indices=[]
        for a in range(0,50000,512):
            y=d[a:a+512]
            score=y@bank
            score.masked_fill_(torch.arange(a,a+len(y),device='cuda')[:,None]==coords[None,:],-2.)
            val,ix=score.topk(K,1)
            sims.append(val.cpu().numpy());indices.append(ix.cpu().numpy())
        ids=pool[np.concatenate(indices)].astype('i')
        sim=np.concatenate(sims)
        control=placebo(g,pool,ids)
        check(omit,ids,control,sim)
        save(dst,ids=ids,control=control,sim=sim,seconds=time.perf_counter()-t)
        print(omit,len(pool),round(time.perf_counter()-t,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):build()

"""Task-only history ablation. Simulated references are separate from cold-start evaluation."""
import time,hashlib
from pathlib import Path
import numpy as np
import lightgbm as lgb
from main import records
from local_postings import OUT,N,DEV
from local_matches import K

SLOTS={'main':([3,4],[0,1,2]),'alternate':([0,4],[1,2,3])}
H=N+DEV

def inputs():
    z=np.load(OUT/'layout.npz')
    ids=z['qids']
    docs=records(Path('data/catalog.json'))
    by_id={x['item_id']:i for i,x in enumerate(docs)}
    raw=records(Path('data/train_gold.json'))
    lookup={x['query_id']:x for x in raw}
    other,=set(lookup)-set(ids)
    rows=[lookup[q] for q in ids]+[lookup[other]]
    g=np.array([by_id[q['item_id']] for q in rows])
    assert np.array_equal(g[:-1],z['gold']) and len(np.unique(g))==20000
    def encode(r):
        digest=hashlib.blake2b(' '.join(r['text'].lower().split()).encode(),digest_size=8).digest()
        return [r['timestamp']/86400000,r['rating'],np.log1p(r['helpful_vote']),
                r['verified_purchase']],int.from_bytes(digest,'big')
    meta,hashes=zip(*(encode(r) for q in rows for r in q['reviews']))
    return g,np.array(meta,dtype='f').reshape(-1,5,4),np.array(hashes,dtype='uint64').reshape(-1,5)

def reference(view,g,training):
    # The simulated bank is fixed before scoring. No labels enter the candidate list.
    if training:
        half=np.random.default_rng(304261).permutation(N)[:N//2]
        known=np.zeros(N,bool)
        known[half]=True
        bank=np.where(known if view=='main' else ~known)[0]
        query=np.arange(N)
    else:
        known=np.zeros(4000,bool)
        known[np.random.default_rng(437).permutation(4000)[:2000]]=True
        query=np.arange(H,H+4000)
        bank=np.r_[np.arange(H),len(g)-1,query[known if view=='main' else ~known]]
        assert len(bank)==18000
    inv=np.full(50000,-1,'i')
    inv[g[bank]]=bank
    return query,inv

def metadata(view,g,meta,digest,pool,training,lookup=None):
    qi,ri=SLOTS[view]
    assert set(qi).isdisjoint(ri)
    if lookup is not None:
        assert not training
    query,inv=reference(view,g,training) if lookup is None else lookup
    ref=inv[pool]
    row,col=np.where(ref>=0)
    rq=query[row]
    rr=ref[row,col]
    # Deny even exact text duplicates across different slots. Hash is never a feature.
    dup=(digest[rq][:,qi,None]==digest[rr][:,None,ri]).any((1,2))
    if training:assert (rq<N).all() and (rr<N).all()
    keep=~dup
    a,b=meta[rq[keep]][:,qi],meta[rr[keep]][:,ri]
    dt=np.abs(a[:,:,None,0]-b[:,None,:,0])
    feats=[np.log1p(dt.min((1,2))),np.log1p(dt.mean((1,2))),np.log1p(dt.min(2).max(1))]
    for w in (30,180,730):
        e=np.exp(-dt/w)
        feats.extend([e.mean((1,2)),e.max(2).mean(1),e.max(1).min(1)])
    for j in range(4):
        x,y=a[:,:,j],b[:,:,j]
        delta=np.abs(x[:,:,None]-y[:,None,:])
        feats.extend([x.mean(1),y.mean(1),x.std(1),y.std(1),np.abs(x.mean(1)-y.mean(1)),
                      delta.mean((1,2)),delta.min((1,2))])
    f=np.full((*pool.shape,len(feats)),np.nan,'f')
    f[row[keep],col[keep]]=np.column_stack(feats)
    return np.concatenate([(ref>=0)[:,:,None],f],axis=-1).astype('f'),int(dup.sum())

def controls(impact,teacher):
    a=np.broadcast_to(np.arange(K),impact.shape)
    blocks=[np.log1p(a)]
    for s in (impact,teacher):
        centered=s-s.mean(1,keepdims=True)
        blocks.extend([s,centered,centered/(s.std(1,keepdims=True)+1e-4),s-s.max(1,keepdims=True),
                       np.log1p(np.argsort(np.argsort(-s,axis=1),axis=1))])
    return np.stack(blocks,axis=-1).astype('f')

def eval_impact(base):
    # Older v260 archives persisted the ranking only. Recover missing logits without refitting.
    z=np.load(OUT/'gold_scope.npz')
    if 'score' in z:return z['score'][DEV:]
    cache=OUT/'history_logits.npy'
    if not cache.exists():
        import torch
        from local_student import Impact
        from local_matches import matches,matrix
        torch.set_num_threads(4)
        model=Impact()
        model.load_state_dict(torch.load(OUT/'gold.pt',map_location='cpu',weights_only=True))
        post=np.load(OUT/'post.npy',mmap_mode='r')
        blocks=[]
        with torch.inference_mode():
            # Same 96-row matrix blocks as local_scope, including the dev prefix.
            all_rows=np.load(OUT/'mined.npz')['rank'][N:,:K]
            for idx,n,c,d in matches(matrix('q'),matrix('ptr'),all_rows,N):
                vals=model(torch.from_numpy(post[idx])).numpy()[np.arange(len(idx)),n-1]
                blocks.append(np.bincount(np.repeat(np.arange(len(c)),c),weights=vals,minlength=len(c)))
        scores=np.concatenate(blocks).reshape(-1,K)[DEV:]
        order=np.take_along_axis(base[:,:K],np.argsort(-scores,axis=1,kind='stable'),axis=1)
        assert np.array_equal(order,z['rank'][DEV:,:K])
        np.save(cache,scores)
    return np.load(cache)

def run(mode):
    dest=OUT/(mode+'.npz')
    if dest.exists():return
    t0=time.perf_counter()
    g,meta,dig=inputs()
    z=np.load(OUT/'matches.npz')
    train=z['pool']
    natural=z['natural']
    candidates=np.load(OUT/'mined.npz')['rank']
    base=candidates[H:]
    assert np.array_equal(candidates[:N,:K][natural],train[natural])
    impact=np.load(OUT/'crossfit.npz')['score']
    teacher=np.load(OUT/'teacher.npz')['oof']
    eval_x=controls(eval_impact(base),
                    np.load(OUT/'direct_tree.npz')['score'][DEV:])
    x=controls(impact,teacher)
    assert np.isfinite(x).all() and np.isfinite(eval_x).all()
    y=(train==g[:N,None])
    supply={}
    if mode=='history':
        blocks=[]
        for view in SLOTS:
            extra,count=metadata(view,g,meta,dig,train,True)
            blocks.append(np.concatenate((x,extra),2)[natural])
            supply['fit_ignored_'+view]=count
        fit=np.concatenate(blocks,0)
        labels=np.tile(y[natural],(2,1))
        del blocks
    else:
        fit=x[natural]
        labels=y[natural]
    m=lgb.LGBMClassifier(n_estimators=115,num_leaves=24,n_jobs=6,learning_rate=.075,
                         min_child_samples=90,max_bin=127,reg_lambda=6,random_state=304261,
                         verbosity=-1,force_col_wise=True)
    m.fit(fit.reshape(-1,fit.shape[-1]),labels.ravel())
    m.booster_.save_model(str(OUT/(mode+'.txt')))
    del fit
    t1=time.perf_counter()
    for view in SLOTS:
        ev=eval_x
        if mode=='history':
            extra,count=metadata(view,g,meta,dig,base[:,:K],False)
            supply['eval_ignored_'+view]=count
            ev=np.concatenate((ev,extra),2)
        score=m.booster_.predict(ev.reshape(-1,ev.shape[-1]),raw_score=True,num_threads=6).reshape(-1,K)
        rank=base.copy()
        rank[:,:K]=np.take_along_axis(base[:,:K],np.argsort(-score,axis=1,kind='stable'),axis=1)
        assert np.array_equal(np.sort(base[:,:K],1),np.sort(rank[:,:K],1))
        supply[view]=rank
        supply[view+'_score']=score
        supply[view+'_reference']=reference(view,g,False)[1]>=0
    np.savez(dest,train=t1-t0,seconds=time.perf_counter()-t1,**supply)
    print(mode,'fit',round(t1-t0,2),'inference',round(time.perf_counter()-t1,2),flush=True)

if __name__=='__main__':
    for name in ('stack','history'):run(name)

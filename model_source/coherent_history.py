"""Time-ordered history discriminator trained on intact vs category-matched
splices. The model cannot see the split boundary, category, absolute review
identity or any retrieval scores. One common history density for every view.
"""
from pathlib import Path
import time,json
from itertools import combinations
import lightgbm as lgb
import numpy as np
from threadpoolctl import threadpool_limits
from main import records
from local_witness import bank,SLOTS
from omitted_gate import ROOT,LOCAL,G,N,DEV,evaluate,historical
OUT=ROOT/'v425_chronology'
OUT.mkdir(exist_ok=True)
CMD='python coherent_history.py'
FOLD=np.load(LOCAL/'crossfit.npz')['fold']
ROUTE=np.random.default_rng(304425).integers(4,size=50000)
ROUTE[G[:N]]=FOLD
PAIRS=np.array(list(combinations(range(5),2))).T

def categories():
    keys={k:i for i,k in enumerate(np.load(LOCAL/'layout.npz')['qids'][:N])}
    names=[None]*N
    for r in records(Path('data/train_gold.json')):
        if r['query_id'] in keys:names[keys[r['query_id']]]=r['category_path']
    assert all(names)
    return np.unique(names,return_inverse=True)[1]

def data():
    z=np.load(ROOT/'v332_family/local.npz')
    assert np.array_equal(z['g'][:-1],G)
    length=np.log1p(np.diff(bank().indptr)).astype('f').reshape(-1,5,1)
    return z['g'],np.concatenate([z['meta'],length],2),z['digest']

def events(m,full):
    # Joint density under unknown origins. Permuting which events were the
    # query leaves the representation unchanged.
    order=np.argsort(m[:,:,0],axis=1)
    h=np.take_along_axis(m,order[:,:,None],1)
    t,r,v,verified,size=h.transpose(2,0,1)
    dt=np.diff(t,axis=1)
    span=t[:,4:]-t[:,:1]
    a=[t[:,[0,2,4]],np.log1p(span),np.log1p(dt),np.sort(dt,axis=1)/(span+1)]
    for val in (r,v,verified,size):
        a.extend([np.sort(val,axis=1),val.mean(1,keepdims=True),val.std(1,keepdims=True)])
    if full:
        i,j=PAIRS
        gap=t[:,j]-t[:,i]
        peak=np.argmax(dt,axis=1)[:,None]+1
        left=(np.arange(5)[None,:]<peak)
        # Did multiple marks change after the same gap? Are two reviews
        # near in age also near in helpfulness at the same rating/length?
        for val in (r,v,verified,size,v/(1+size),v-.4*size):
            diff=val[:,j]-val[:,i]
            a.extend([val,np.diff(val,axis=1),
                ((left*val).sum(1,keepdims=True)/peak-((~left)*val).sum(1,keepdims=True)/(5-peak)),
                (diff/(1+gap/90)).mean(1,keepdims=True),
                (np.abs(diff)/(1+gap/90)).mean(1,keepdims=True)])
        def center(x):return x-x.mean(1,keepdims=True)
        for u,w in [(size,v),(verified,v),(r,v),(r,verified),(r,size)]:
            a.append((center(u)*center(w)).mean(1,keepdims=True))
    return np.column_stack(a).astype('f')

def learn(m,digest,leaf,k,full):
    name=OUT/f'density_{full}_{k}'
    if name.with_suffix('.txt').exists():return lgb.Booster(model_file=str(name.with_suffix('.txt')))
    start=time.perf_counter()
    rng=np.random.default_rng(304425+k)
    ix=np.flatnonzero(FOLD!=k)
    assert not np.intersect1d(G[ix],G[:N][FOLD==k]).size
    # Four independent within-category random cyclic matchings, preserving
    # the marginal frequency of each product on either side of a splice.
    neg=[]
    for _ in range(4):
        other=np.full(N,-1)
        for c in np.unique(leaf[ix]):
            b=rng.permutation(ix[leaf[ix]==c])
            if len(b)>1:other[b]=np.roll(b,1)
        own=ix[other[ix]>=0];ref=other[own]
        assert (own!=ref).all() and (leaf[own]==leaf[ref]).all()
        pick=rng.random((len(own),5)).argsort(1)
        x=own[:,None];z=ref[:,None]
        keep=~(digest[x,pick[:,:2]][:,:,None]==digest[z,pick[:,2:]][:,None,:]).any((1,2))
        neg.append(np.concatenate([m[x,pick[:,:2]],m[z,pick[:,2:]]],1)[keep])
    positive=m[ix]
    h=np.concatenate([positive,*neg])
    y=np.arange(len(h))<len(positive)
    x=events(h,full)
    fit=lgb.LGBMClassifier(n_estimators=160,num_leaves=17,min_child_samples=80,reg_lambda=4,
            learning_rate=.06,n_jobs=4,verbosity=-1,force_col_wise=True,random_state=304425)
    fit.fit(x,y)
    fit.booster_.save_model(str(name.with_suffix('.txt')))
    name.with_suffix('.json').write_text(json.dumps(dict(fit=len(ix),negative=int((~y).sum()),seconds=time.perf_counter()-start)))
    return fit.booster_

class PointProcess:
    def __init__(self,source,leaf,full):
        g,self.m,self.digest=source
        self.inv=np.full(50000,-1,'i');self.inv[g]=np.arange(len(g))
        self.full=full
        self.models=[learn(self.m,self.digest,leaf,k,full) for k in range(4)]
    def __call__(self,p,q,known,v,dev):
        f=OUT/f'hist_{self.full}_{dev}_{v}.npz'
        if not f.exists():
            a,b=SLOTS[v]
            assert set(a).isdisjoint(b)
            idx=self.inv[p]
            assert (idx[known]>=0).all()
            i,j=np.where(known)
            rq,rr=q[i],idx[i,j]
            clean=~(self.digest[rq][:,a,None]==self.digest[rr][:,None,b]).any((1,2))
            x=np.zeros(p.shape,'f')
            for k,model in enumerate(self.models):
                rows=np.flatnonzero(clean&(ROUTE[p[i,j]]==k))
                for s in range(0,len(rows),8192):
                    sel=rows[s:s+8192]
                    h=np.concatenate([self.m[rq[sel]][:,a],self.m[rr[sel]][:,b]],1)
                    x[i[sel],j[sel]]=model.predict(events(h,self.full),raw_score=True,num_threads=4)+np.log(4.)
            # No signal for an absent reference or an overlapping review.
            assert not x[~known].any()
            np.savez(f,x=x,p=p,excluded=int((~clean).sum()))
        z=np.load(f)
        assert np.array_equal(p,z['p'])
        return z['x'][:,:,None]
def run():
    source=data();leaf=categories()
    for full in (False,True):
        fn=PointProcess(source,leaf,full)
        key='v426_mark_process' if full else 'v425_marginals'
        report=evaluate(key,fn,CMD,'Intact vs same-category spliced histories, '+('ordered marks' if full else 'marginal marks'),
            train=sum(json.loads((OUT/f'density_{full}_{k}.json').read_text())['seconds'] for k in range(4)))
        if not full:control=report
        elif report['transfer'] and all(report['stats'][v]['log_gain']>control['stats'][v]['log_gain'] for v in SLOTS):
            historical('v427_mark_market',fn,key,CMD,'Chronological mark likelihood in v394')
if __name__=='__main__':
    with threadpool_limits(4):run()

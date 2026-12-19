"""Rebuild the frozen v435 nominees from v522 cached sufficient statistics."""
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from official_522_inputs import OUT as OLD,save,DIR
from background_retrieval import OUT as REV,TEMP
T=OLD.parent/'v571_official'
T.mkdir(exist_ok=True)
ROOT=T.parent
def raw(ids):
    src=[np.load(OLD/f'{k}.npz') for k in ['task','bert']]
    assert all(np.array_equal(ids,s['qids']) for s in src)
    return normalize(src[0]['vec'].mean(1)),src[1]['vec'].astype('f')
def run():
    dest=T/'positions.npz'
    if dest.exists():return
    mem=np.load(DIR/'memory.npz')
    ids=mem['qids'];known=mem['inv']>=0
    z=np.load(ROOT/'v401_official/panels.npz')
    o=np.load(OLD/'scores.npz')
    p=z['p']
    assert p.shape==(19858,300)
    assert np.array_equal(ids,z['qids']) and np.array_equal(ids,o['qids']) and np.array_equal(p,o['p'])
    queries=raw(ids)
    cost=[dict(np.load(REV/f'channel{k}.npz')) for k in range(2)]
    pop=np.load(ROOT/'v479_population/structural.npz')['signals']
    model=np.load(ROOT/'v405_comparisons/v484_joint.npz')
    w=model['beta']
    mean=o['mean']
    base=z['score']
    delta=np.empty(p.shape,'d')
    for i in range(0,len(ids),48):
        sl=slice(i,i+48);h=p[sl]
        values=[]
        for q,a,temp in zip(queries,cost,TEMP):
            r=np.einsum('ij,ikj->ik',q[sl],a['docs'][h])/temp-a['norm'][h]
            values.append(r-r.mean(1,keepdims=True))
        joint=np.dstack([*values,np.minimum(*values),pop[h]*(~known[h])[:,:,None]])
        x=np.concatenate([joint*flag[:,:,None] for flag in (~known[h],known[h])],2).astype('f')
        delta[sl]=x@w
    first=base+(mean-delta)
    idx=np.argsort(-first,axis=1,kind='stable')[:,:25]
    head=np.take_along_axis(p,idx,axis=1)
    assert np.isfinite(first).all() and (np.diff(np.sort(head,axis=1),axis=1)>0).all()
    save(dest,qids=ids,idx=idx,head=head,p=p,base=base+mean,known=known)
    print('official panel ready',p.shape,head.shape,flush=True)
if __name__=='__main__':
    with threadpool_limits(3):run()

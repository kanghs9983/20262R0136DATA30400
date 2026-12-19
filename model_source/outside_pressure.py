"""v324-v325. Recover uncensored outside demand on catalog items missing from
a row's nominations, without promoting an unscored backup as the answer.
"""
import time,json
import numpy as np
from threadpoolctl import threadpool_limits
from choice_fusion import lookup
from exchange_benchmark import OUT,VIEWS,current,log,ROOT
from market_transfer import replay,instrument
from fusion_benchmark import prior

def clear(p,s,w):
    # The market total is defined even where a query sent no bid.
    a=np.exp(np.clip(s.astype('d')*w[0]-w[1],-30,30))
    price=np.zeros_like(a)
    for _ in range(10):
        terms=a*np.exp(-price)
        offer=a/(1+np.maximum(0.,terms.sum(1,keepdims=True)-terms))
        total=np.bincount(p.ravel(),weights=offer.ravel(),minlength=50000)
        price=np.log1p(np.maximum(total[p]-offer,0.))
    return price,np.log1p(total)

def market(v):
    p=np.load(OUT/f'panel_held_{v}.npz')['pool']
    s=np.load(OUT/f'utility_{v}.npz')['held']
    w=json.loads((OUT/'v312_cavity.json').read_bytes())['details']['calibration']
    saved=np.load(OUT/f'cavity_{v}.npz')['price']
    file=OUT/f'totals_{v}.npy'
    if not file.exists():
        price,totals=clear(p,s,w)
        np.testing.assert_allclose(price,saved,atol=1.e-10)
        np.save(file,totals)
    return p,s,saved,np.load(file)

def supplement(p,s,price,totals,t):
    val=lookup(t,p,price)
    score=lookup(t,p,s)
    missing=~np.isfinite(val)
    # Corresponding own bid is exactly zero outside the slate. A missing
    # nomination carries no positive local evidence, including as challenger.
    cost=np.where(missing,totals[t],val)
    merit=np.where(missing,-np.inf,score)
    return cost,merit,missing

def run():
    start=time.perf_counter()
    ids,g,m=current()
    base={**m,'qids':ids}
    old=np.load(OUT/'v316_replay.npz')
    results=[{},{}]
    notes={}
    a,b,_,_=instrument()
    single=clear(a,b,[1.,0.])
    for v in VIEWS:
        heads=prior(v,ids)
        q,s,price,totals=market(v)
        origin=np.load(ROOT/f'v240_cold_capacity/{v}.npz')
        assert np.array_equal(ids,origin['qids'])
        pool,x,y=heads
        order=np.argsort(-np.where((x>0)&(y>0)&(pool>=0),x*y,-1.),1,kind='stable')
        short=np.take_along_axis(pool,order[:,:48],1)
        assert short.min()>=0
        # Only gather the exact union of products evaluated by the previous rule.
        t=np.column_stack([m[v],origin['items'],short])
        c,u,absent=supplement(q,s,price,totals,t)
        d,aux,outside=supplement(a,b,*single,t)
        # A slot may occur multiple times in t. All copies have identical values.
        raw=lookup(t,q,price)
        original=replay(base,v,heads,t,np.where(absent,np.nan,u),raw)
        assert np.array_equal(original,old[v])
        with np.errstate(invalid='ignore'):
            complete=replay(base,v,heads,t,u,c)
            # Conditional fallback judge: allow a missing local comparison
            # only if BOTH products were scored by the other task-only market.
            alternative=replay(base,v,heads,t,np.where(outside,np.nan,aux),np.where(outside,np.nan,d))
        active=(complete!=m[v]).any(1)
        result=np.where(active[:,None],complete,alternative)
        results[0][v]=complete
        results[1][v]=result
        notes[v]=dict(missing_incumbents=int(absent[:,:10].sum()),
            high_outside=int((absent[:,:10]&(c[:,:10]>np.log(2.))).sum()),
            missing_both=int((absent[:,:10]&outside[:,:10]).sum()),
            vs316=int((complete!=original).any(1).sum()),
            secondary=int((result!=complete).any(1).sum()))
    for pred,key,msg in zip(results,['v324_complete','v325_second'],
          ['Uncensored catalog pressure for missing nominations',
           'Full pressure then fallback to independent catalog market on unchanged rows']):
        log(key,pred,'python outside_pressure.py',msg,dict(seconds=time.perf_counter()-start,
            scope='both arms including exact replay, cached retrieval'),notes)
    print(notes)

if __name__=='__main__':
    with threadpool_limits(3):run()

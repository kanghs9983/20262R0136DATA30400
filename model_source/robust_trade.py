"""Evaluate all observed free edges rather than zipping two rankings.
Use four paired differences and the archived uncertainty matrices. Hold
the first five, protected and previously edited slots fixed. No fitting."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from exchange_benchmark import ROOT,OUT as EX,VIEWS,current,ranks
from audit_local_index import difference
from exchange_benchmark import log

CMD='python decision_trace.py && python robust_trade.py'
OUT=ROOT/'v361_policy'

def edges(v,old,direct=False,override=None):
    tr=np.load(OUT/f'{v}.npz')
    c=np.load(ROOT/f'v240_cold_capacity/{v}.npz')
    p=c['items']
    anchor=tr['pred']
    assert np.array_equal(anchor,np.load(EX/'v358_format.npz')[v])
    if direct:anchor=old
    if override is not None:
        assert not direct
        anchor=override
    original=old if direct else np.load(EX/'v344_replay.npz')[v]
    i,ok=admissible(c,tr['measured'],old,original,anchor)
    return tr,p,anchor,i,ok

def admissible(c,measured,old,original,anchor):
    p=c['items']
    eq=anchor[:,5:,None]==p[:,None,:]
    i=eq.argmax(2)
    h=np.arange(len(i))[:,None]
    protected=np.column_stack([c['protect'],np.zeros_like(p[:,5:],bool)])
    # Preserve any slot that changed in either earlier step including reversals.
    drop=eq.any(2)&measured[h,i]&~protected[h,i]
    drop&=(old[:,5:]==original[:,5:])&(anchor[:,5:]==original[:,5:])
    put=measured&~(p[:,:,None]==anchor[:,None,:]).any(2)&~protected
    ok=drop[:,:,None]&put[:,None]
    return i,ok

def compare(tr,i,ok):
    rows,j,k=np.where(ok)
    cols=i[rows,j]
    min_gain=np.full(len(rows),np.inf)
    largest=np.full(len(rows),-np.inf)
    cov=tr['cov']
    fold=tr['fold'][rows]
    raw=tr['raw']
    inc=tr['inc']
    shape=inc[rows,k]-inc[rows,cols]
    for a,(x,s) in enumerate(zip(tr['features'],tr['offset'])):
        d=x[rows,k]-x[rows,cols]
        se=np.zeros(len(d))
        for l,w in enumerate(cov):
            z=fold==l
            se[z]=np.sqrt(((d[z]@w)*d[z]).sum(1).clip(min=0))
        for r in raw:
            y=s+r
            margin=y[rows,k]-y[rows,cols]
            min_gain=np.minimum(min_gain,margin+shape-se)
            largest=np.maximum(largest,margin)
    assert np.isfinite(min_gain).all()
    def fill(x):
        mat=np.full(ok.shape,-np.inf,'f')
        mat[rows,j,k]=x
        return mat
    return fill(min_gain),fill(largest)

def apply(p,anchor,score):
    merit=score.reshape(len(p),-1)
    r=np.flatnonzero(merit.max(1)>0)
    j,k=np.divmod(merit[r].argmax(1),p.shape[1])
    new=anchor.copy()
    new[r,5+j]=p[r,k]
    return new

def run():
    t=time.perf_counter()
    _,g,old=current()
    keys=['v361_edges','v362_reversal']
    preds={k:{} for k in keys}
    info={k:{} for k in keys}
    for v in VIEWS:
        tr,p,base,i,ok=edges(v,old[v])
        low,high=compare(tr,i,ok)
        np.savez(OUT/f'edges_{v}.npz',low=low,high=high,i=i)
        for name,s in zip(keys,[low,np.where(high<=0,low,-np.inf)]):
            y=apply(p,base,s)
            assert np.array_equal(y[:,:5],base[:,:5])
            assert ((y!=base).sum(1)<=1).all()
            preds[name][v]=y
            info[name][v]=dict(changed=int((y!=base).any(1).sum()),available=int((s>0).any(1).sum()),
                vs358=difference(ranks(y,g),ranks(base,g)))
    for key in keys:
        log(key,preds[key],CMD,'Worst-case confidence across every measured challenger and free slot, '+key,
            dict(seconds=time.perf_counter()-t,scope='both rules from cached decision trace'),info[key])
        print(info[key])
if __name__=='__main__':
    with threadpool_limits(3):run()

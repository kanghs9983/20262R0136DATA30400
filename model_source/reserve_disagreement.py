"""Can a disagreement discount protect correct v399 decisions?
Keep proposed replacements unchanged. Every reference has two independent
sources of probability mass: the complement allocator and an archived head.
Use the unnormalized geometric overlap, retaining the disagreement as abstention.
"""
import time,numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from v379_benchmark import record,OUT,VIEWS,champion,difference,ranks
from paired_reserve import prepare,DEST,prior,lookup
CMD='python joint_reserve.py && python reserve_disagreement.py'

def guard(v,b,y,heads,expert,*,market=None):
    rows,col=np.where(b!=y)
    assert len(rows)==len(np.unique(rows)) and (col>=5).all()
    inc,drop=y[rows,col],b[rows,col]
    m=np.load(DEST/('pressure_'+v+'.npz')) if market is None else market
    p=m['p'][rows]
    w=np.load(DEST/'market_params.npz')['w']
    score=m['score'][rows]*w[0]-w[1]-m['price'][rows]
    prob=softmax(np.column_stack([score,np.zeros(len(rows))]),1)[:,:-1]
    seen=(p[:,:,None]==b[rows,None,:]).any(2)
    pair=np.stack([inc,drop],1)
    r=lookup(pair,p,prob)
    share=r[:,0]/np.maximum(1.-(prob*seen).sum(1),1.e-10)
    risk=[r[:,1]]
    for channel in expert['prob']:
        t=lookup(pair,expert['p'][rows],channel[rows])[:,1]
        risk.append(np.where(np.isfinite(t),t,0.))
    overlap=[]
    for h in heads[1:]:
        scores=h[rows]
        pool=heads[0][rows]
        scale=scores.sum(1).clip(min=1.)
        previous=lookup(b[rows],pool,scores)
        reserve=np.maximum(0.,1.-np.nansum(previous,1)/scale)
        a,c=(lookup(pair,pool,scores)/scale[:,None]).T
        risk.append(c)
        overlap.append(np.sqrt(np.maximum(0.,reserve*share*a)))
    # Missing head evidence implies abstention.
    agree=np.minimum.reduce(overlap)>np.maximum.reduce(risk)
    pred=b.copy()
    pred[rows[agree],col[agree]]=inc[agree]
    return pred,dict(admitted=int(agree.sum()),abstain=int((~agree).sum()))

def run():
    if (OUT/'v401_overlap.json').exists():return
    ids,g,a,_=champion()
    x=prepare()
    c=np.load(OUT/'v399_tempered.npz')
    z=np.load(OUT/'v400_joint.npz')
    t=time.perf_counter()
    pred={};details={}
    for v in VIEWS:
        pred[v],s=guard(v,c[v],z[v],prior(v,ids),x)
        details[v]=dict(**s,vs400=difference(ranks(pred[v],g),ranks(z[v],g)))
    record('v401_overlap',pred,CMD,'Abstain on disputed reference mass, otherwise retain v400 offer',
           dict(seconds=time.perf_counter()-t,scope='fixed v399 and v400'),details)
    print(details,flush=True)
if __name__=='__main__':
    with threadpool_limits(3):run()

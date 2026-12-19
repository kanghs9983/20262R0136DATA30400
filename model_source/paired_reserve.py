"""Estimate downside from disjoint catalog-only experts. Calibrate the dummy
(no candidate) on development. Preserve on either expert's top-ten support.
No challenger score is fitted on a historical decision or historical target."""
import numpy as np,time
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from v379_benchmark import champion,OUT,record,VIEWS,LOCAL
from consent_fusion import DEST,DEV,N,G,ROOT,CLOCK,TERM
from density_validation import D,E
from decoy_reference import paired
from fusion_benchmark import prior
from choice_fusion import lookup
CMD='python reference_bridge.py && python paired_reserve.py'

def prepare():
    path=DEST/'protect.npz'
    if path.exists():return dict(np.load(path))
    t=time.perf_counter()
    z=np.load(D/'store_pair.npz')
    p=z['pool']
    h=np.load(CLOCK/'calibrated_oof.npz')
    m=np.load(TERM/'calibration.npz')
    b=z['on']+np.load(E/'v371_rank.npz')['delta']
    x=np.load(TERM/'slate.npz')['x']
    y=p[:DEV]==G[N:N+DEV,None]
    target=np.where(y.any(1),y.argmax(1),p.shape[1])
    prob=[];rank=[];params=[]
    for s,ref in [(h['s'],h['rank']),(b+np.einsum('ijk,ik->ij',x,m['weights']),m['rank'])]:
        assert np.array_equal(ref,np.take_along_axis(p,np.argsort(-s,axis=1,kind='stable'),1))
        def logits(a,w):return np.column_stack([a*w[0],np.full(len(a),w[1])])
        def obj(w):
            u=logits(s[:DEV].astype('d'),w)
            return logsumexp(u,1).sum()-u[np.arange(DEV),target].sum()+.5*w@w
        fit=minimize(obj,[1.,-3.],bounds=[(.1,3.),(-20.,20.)],method='L-BFGS-B')
        assert fit.success
        params.append(fit.x)
        prob.append(softmax(logits(s[DEV:],fit.x),1)[:,:-1])
        rank.append(ref[DEV:,:10])
    np.savez(path,p=p[DEV:],prob=prob,top=rank,w=params,train=time.perf_counter()-t)
    return dict(np.load(path))

def vote(anchor,heads,v,experts,permit_cold,*,market=None,bank=None):
    m=np.load(DEST/('pressure_'+v+'.npz')) if market is None else market
    w=np.load(DEST/'market_params.npz')['w']
    p=m['p']
    s=m['score']*w[0]-w[1]-m['price']
    prob=softmax(np.column_stack([s,np.zeros(len(p))]),1)[:,:-1]
    direct,u,t,k=paired(False,v) if bank is None else bank
    if bank is None:assert np.array_equal(k,np.load(LOCAL/'witness.npz')[v+'_reference'])
    seen=(p[:,:,None]==anchor[:,None,:]).any(2)
    bank=np.isfinite(lookup(p,direct,np.minimum(u,t)))
    warm=k[p]&bank
    agree=(p[None,:,:,None]==experts['top'][:,:,None,:]).any(3).all(0)
    elig=warm|(~k[p]&agree&permit_cold)
    free=np.where(elig&~seen,prob,0.)
    ix=np.arange(len(p));take=free.argmax(1)
    inc=p[ix,take];mass=free[ix,take]
    share=mass/np.maximum(1-(seen*prob).sum(1),1.e-10)
    costs=[];res=[]
    for channel in heads[1:]:
        z=lookup(anchor,heads[0],channel)
        measured=np.isfinite(z)&(z>0)
        total=np.maximum(1.,channel.sum(1))
        costs.append(np.where(measured,z/total[:,None],np.inf))
        res.append(np.maximum(0,1-np.where(measured,z,0).sum(1)/total))
    # Each catalog model can protect its own confident decisions. Outside
    # the 112-list, abstain from that vote rather than treating missing as a score.
    supported=(anchor[None,:,:,None]==experts['top'][:,:,None,:]).any((0,3))
    for channel in experts['prob']:
        x=lookup(anchor,experts['p'],channel)
        costs.append(np.where(np.isfinite(x),x,-np.inf))
    d=lookup(anchor,p,prob)
    costs.append(np.where(np.isfinite(d)&~supported,d,np.inf))
    risk=np.maximum.reduce(costs)[:,5:]
    take=risk.argmin(1)
    safe=share*np.minimum.reduce(res)>risk.min(1)
    rows=np.flatnonzero((mass>1/11)&safe)
    out=anchor.copy()
    out[rows,5+take[rows]]=inc[rows]
    assert np.array_equal(out[:,:5],anchor[:,:5]) and not (anchor[rows]==inc[rows,None]).any()
    return out,dict(swaps=len(rows),cold=int((~k[inc[rows]]).sum()),supported=int(supported[:,5:].sum()))

def run():
    ids,g,a,_=champion()
    x=prepare()
    for key,cold in [('v397_protection',False),('v398_dual',True)]:
        if (OUT/(key+'.json')).exists():continue
        t=time.perf_counter();results={};stats={}
        for v in VIEWS:
            results[v],stats[v]=vote(a[v],prior(v,ids),v,x,cold)
        print(key,stats,flush=True)
        record(key,results,CMD,'Calibrated catalog downside with '+('dual offers' if cold else 'reference offers'),
               dict(train=float(x['train']),seconds=time.perf_counter()-t,scope='cached catalog and bank scores'),stats)
if __name__=='__main__':
    with threadpool_limits(3):run()

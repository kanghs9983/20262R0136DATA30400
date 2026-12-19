"""Separate likelihood added by v528/v529 from that of a retrained control
with the same gallery, easy/hard negatives, lexical features and query bundles.
A full likelihood score is not evidence of an incremental improvement.
"""
import time,json
import numpy as np
from scipy.special import logsumexp,softmax
from threadpoolctl import threadpool_limits
from large_views import U,fit
from v522_benchmark import DEV,N,LOCAL,OUT,VIEWS,ROOT,record,ranks,difference,champion
from choice_fusion import lookup
from fusion_benchmark import prior
from projected_slate import project_masked,match
from type_protection import transitions
from outside_pressure import clear
T=ROOT/'v542_ratio'
T.mkdir(exist_ok=True)
CMD='python retrieval_ratio.py'
BASE=[0,8,9,10,11]

def ablate():
    path=T/'control.npz'
    if path.exists():return dict(np.load(path))
    a=np.load(U/'dev.npz')
    w=np.load(U/'choice.npz')
    t=time.perf_counter()
    x=a['x'];p=a['p']
    folds=w['which'][:DEV]
    g=np.load(LOCAL/'layout.npz')['gold'][N:N+DEV]
    y=p==g[:,None]
    keep=y.any(1)
    reduced=x[:,:,BASE]
    prev=[];full=[]
    for j in range(5):
        tr=folds!=j
        assert not np.intersect1d(g[tr],g[~tr]).size
        prev.append(fit(reduced[tr],y[tr]))
        full.append(w['v530_catalog'][j])
    ref=np.einsum('ijk,ik->ij',reduced,np.array(prev)[folds])
    post=np.einsum('ijk,ik->ij',x,np.array(full)[folds])
    beta=fit(reduced,y)
    def log(s):return ((s*y).sum(1)-logsumexp(s,1))[keep]
    def rank(s):return np.take_along_axis(p,np.argsort(-s,axis=1,kind='stable'),1)
    b,r=rank(ref),rank(post)
    change=difference(ranks(r,g),ranks(b,g))
    gain=log(post)-log(ref)
    stats=dict(control='matched 640 natural development nominations, not full 50k recall',
               gain=float(gain.mean()),fold_gain=[float(gain[folds[keep]==j].mean()) for j in range(5)],
               hits=int((ranks(r,g)<=10).sum()),base_hits=int((ranks(b,g)<=10).sum()),delta=change)
    ok=gain.mean()>0 and change['net']>0
    np.savez(path,beta=beta,folds=prev,base=b,rank=r,transfer=ok,train=time.perf_counter()-t)
    (T/'details.json').write_text(json.dumps(stats,indent=2))
    print('isolated metric and review lift',stats,flush=True)
    return dict(np.load(path))

def decide(a,heads,p,delta,market):
    """Minimum-change posterior on shared support. Never guess missing prices."""
    inside=(p[:,:,None]==a[:,None,:]).any(2)
    def gap(x):return x[:,None,:]-lookup(a[:,5:],p,x)[:,:,None]
    room=gap(delta)
    confirmed=gap(market)
    for h in heads[1:]:
        u=lookup(p,heads[0],h)
        valid=np.isfinite(u)&(u>0)
        proj=project_masked(u,inside,valid)
        approved=np.where(valid,proj,np.nan)
        room=np.minimum(room,gap(np.log(approved)+delta))
    strength=np.minimum(room,confirmed)
    ok=(~inside[:,None,:])&np.isfinite(strength)&(strength>0)
    benefit=softmax(market,1)[:,None,:]*(-np.expm1(-np.where(ok,strength,0.)))
    return match(a,p,benefit)

def run():
    z=ablate()
    if not z['transfer']:return
    key='v543_ratio'
    if (OUT/(key+'.json')).exists():return
    ids,g,a,_=champion()
    t=time.perf_counter()
    w=np.load(U/'choice.npz')['v530_catalog'][-1]
    pred={};details={}
    for v in VIEWS:
        m=np.load(OUT/f'v485_joint_market_{v}.npz')
        p=m['p']
        ch=np.load(U/f'channels_{v}.npz')
        assert np.array_equal(p,ch['p'][DEV:])
        x=ch['x'][DEV:]
        s=(x@w).astype('d')
        np.testing.assert_allclose(s,np.load(U/'v530_catalog.npz')[v][DEV:],atol=1e-4)
        b=x[:,:,BASE]@z['beta']
        delta=s-b
        raw=(m['s']+m['w'][1]+m['price'])/m['w'][0]
        # The correction is in conditional logit units. Match the original
        # panel partition before recomputing cohort-wide product pressure.
        new=raw+delta
        new+=logsumexp(raw,1,keepdims=True)-logsumexp(new,1,keepdims=True)
        cost,_=clear(p,new,m['w'])
        post=m['w'][0]*new-m['w'][1]-cost
        step=post-m['s']
        heads=prior(v,ids)
        y=decide(a[v],heads,p,step,post)
        assert np.array_equal(a[v],decide(a[v],heads,p,np.zeros_like(step),m['s']))
        pred[v]=y
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        details[v]=dict(transitions=transitions(g,k,a[v],y),counts=np.bincount((a[v]!=y).sum(1),minlength=6).tolist())
    record(key,pred,CMD,'Counterfactual likelihood ratio of learned E5 metric plus individual reviews over v522',
           dict(seconds=time.perf_counter()-t,train=float(z['train']),scope='fixed frozen channels and market costs'),details)
    print(details,flush=True)
if __name__=='__main__':
    with threadpool_limits(2):run()

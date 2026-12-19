"""Shared held and official transformations for v376 and v379.
Run the choice market once per complete cohort, then bounded row batches.
No fitting. The functions here never consume evaluation labels."""
import numpy as np
from availability_auction import exchange
from outside_pressure import supplement
from audit_slate import offer
from audit_transport import stable
from transport_policy import cold,combine
from robust_trade import admissible,compare,apply
from decoy_reference import policy
from paired_market import gather

NAMES=('v376_conditional','v379_early')
def history(c,theta,span,base,heads,market,peer):
    items,x,y=heads
    good=(x>0)&(y>0)&(items>=0)
    order=np.argsort(-np.where(good,x*y,-1.),1,kind='stable')
    short=np.take_along_axis(items,order[:,:48],1)
    assert short.min()>=0
    t=np.column_stack([base,c['items'],short])
    cost,u,_=supplement(*market,t)
    with np.errstate(invalid='ignore'):
        first=exchange(base,heads,t,u,cost)[0]
    fallback=offer(c,theta,span,-cost[:,10:63],base)
    a=np.where((first!=base).any(1)[:,None],first,fallback)
    left,right=[offer(c,theta,span,s,base) for s in peer]
    use=(left==right).all(1)&(a==base).all(1)
    return a,np.where(use[:,None],left,a)

def conditions(c,theta,span,dense,data,weights):
    mu,sd,beta,cov=theta
    p=c['items']
    q=data['pool'][:,:64]
    assert np.array_equal(data['pool'][:,64:],p)
    seen=(p[:,:,None]==q[:,None,:]).any(2)
    good=c['valid']&~c['known']&(data['pos'][:,64:].min(2)<300)
    pool=np.column_stack([q,np.where(good&~seen,p,-1)])
    measured=c['valid']&~c['known']&(seen|good)
    raw=np.stack([gather(p,pool,(data['late'+n]-data['control'+n])*weights[int(n)])
                  for n in ('64','112')])
    alt=c['x'].copy()
    eq=p[:,:,None]==dense[:,None,:]
    hit=eq.any(2)
    alt[:,:,13]=-np.log1p(np.where(hit,eq.argmax(2),300))
    alt[:,:,14]=hit
    features=np.stack([((a-mu)/sd).clip(-6,6) for a in (c['x'],alt)])
    offset=span+np.einsum('bijk,k->bij',features,beta)
    return dict(raw=raw,offset=offset,features=features.astype('f'),measured=measured,
                fold=np.zeros(len(p),'i'),cov=cov[None])

def run_batch(c,theta,span,dense,fixed,base,heads,market,peer,known,data,weights,shifts,bank,curves):
    a,locked=history(c,theta,span,base,heads,market,peer)
    tr=conditions(c,theta,span,dense,data,weights)
    warm=np.where(known[fixed],base,fixed)
    result={'v324_complete':a,'v344_replay':locked}
    for key,start,early,final in [(NAMES[0],'v358_format',shifts['simple'],shifts['finish']),
                                  (NAMES[1],'joint_early',shifts['complete'],shifts['complete'][:,64:])]:
        _,_,signals=cold(c,theta,span,dense,fixed,known,data,weights,increment=early)
        left,right=[combine(fixed,known,warm,x) for x in signals[1:]]
        trial,_=stable(base,left,right)
        anchor=np.where((locked!=base).any(1)[:,None],locked,trial)
        result[start]=anchor
        i,ok=admissible(c,tr['measured'],base,locked,anchor)
        tr['inc']=final
        low,_=compare(tr,i,ok)
        cand=apply(c['items'],anchor,low)
        _,pred,_=policy(base,cand,heads,*bank,*curves)
        assert np.array_equal(pred[anchor!=base],anchor[anchor!=base])
        assert np.logical_and(pred>=0,pred<50000).all() and (np.diff(np.sort(pred,1),axis=1)>0).all()
        result[key]=pred
    return result

"""Keep the evidence ledger of the incumbent before applying a new ratio.

v543 allowed weak old heads to tie at projection even when a much stronger
catalog-only model had already preserved the current choice. Two diagnostics:
(1) replay v522 including the extra conditional evidence with its original
uncertainty gate, (2) admit simultaneous projected changes only with the
original cold certificate. Both are exploratory after v543 error attribution.
"""
import time,numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from v522_benchmark import OUT,ROOT,LOCAL,VIEWS,DEV,champion,record
from retrieval_ratio import BASE,T,U,decide
from full_shift import shifts
from conditional_frontier import gap,snapshot,intervene
from choice_fusion import lookup
from wide_consensus import compare
from type_protection import transitions,policy
from outside_pressure import clear
from fusion_benchmark import prior
CMD='python retrieval_ratio.py && python stateful_odds.py'

def update(v,p,s,fold):
    m=np.load(OUT/f'v485_joint_market_{v}.npz')
    w=m['w']
    a=np.load(U/'choice.npz')['v530_catalog']
    z=np.load(T/'control.npz')
    ch=np.load(U/f'channels_{v}.npz')
    assert np.array_equal(ch['p'][DEV:],p) and np.array_equal(m['p'],p)
    x=ch['x'][DEV:];b=x[:,:,BASE]
    inc=(x@a[-1]).astype('d')-b@z['beta']
    raw=(s+w[1]+m['price'])/w[0]
    new=raw+inc
    new+=logsumexp(raw,1,keepdims=True)-logsumexp(new,1,keepdims=True)
    cost,_=clear(p,new,w)
    post=new*w[0]-w[1]-cost
    adjusted=fold.copy()
    for j,ablation in enumerate(z['folds']):
        adjusted[j]+=x@a[j]-b@ablation
    np.savez(T/f'extension_{v}.npz',p=p,post=post,fold=adjusted)
    return post,adjusted

def certify(anchor,old,proposal,k,f,p,delta,newdelta,posterior):
    # A previous swap changes the uncertainty comparison. Only use the
    # margin for an unchanged slot that was measured on both sides.
    tail=anchor[:,5:]
    intact=tail==old[:,5:]
    def diff(a):return gap(lookup(f['p'],p,a),f['i'])
    prev=f['low']+diff(delta)
    new=f['low']+diff(newdelta)
    valid=f['ok']&intact[:,:,None]&(prev<=0)&(new>0)&(diff(posterior)>0)
    valid&=f['p'][:,None,:]==proposal[:,5:,None]
    allow=np.column_stack([np.zeros((len(anchor),5),bool),valid.any(2)])
    # Reference incumbents have no catalog-only certificate, so the two
    # projected old heads in the proposal remain their authorization.
    safe=np.where(allow|k[anchor],proposal,anchor)
    assert (np.diff(np.sort(safe,axis=1),axis=1)>0).all()
    assert (safe[:,:5]==anchor[:,:5]).all()
    return safe

def run():
    keys=['v544_replay','v545_certificate']
    if all((OUT/(name+'.json')).exists() for name in keys):return
    ids,g,a,old=champion()
    t=time.perf_counter()
    pred=[{},{}];detail=[{},{}]
    for v in VIEWS:
        p,s,fold,(_,_,d)=shifts(v)
        f=snapshot(v)
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        heads=prior(v,ids)
        assert np.array_equal(f['anchor'],old[v])
        def compose(z,w,step):
            cold,_=intervene(f,lookup(f['p'],p,step),lookup(f['p'],p,z))
            wide,_=compare(old[v],heads,p,z,w,k)
            return policy(old[v],cold,wide,k)
        assert np.array_equal(compose(s,fold,d),a[v])
        post,h=update(v,p,s,fold)
        step=d+(post-s)
        pred[0][v]=compose(post,h,step)
        y=np.load(OUT/'v543_ratio.npz')[v]
        assert np.array_equal(y,decide(a[v],heads,p,post-s,post))
        pred[1][v]=certify(a[v],old[v],y,k,f,p,d,step,post)
        for j,b in enumerate(pred):
            detail[j][v]=transitions(g,k,a[v],b[v])
    for j,name in enumerate(keys):
        record(name,pred[j],CMD,['Replay original v522 policy with updated jackknife evidence',
                  'Retain prior decision margins on cold changes at v543 proposals'][j],
              dict(seconds=time.perf_counter()-t,scope='shared cached likelihood recomputation and control replay'),detail[j])
if __name__=='__main__':
    with threadpool_limits(2):run()

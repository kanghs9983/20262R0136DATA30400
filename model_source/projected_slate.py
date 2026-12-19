"""Whole-slate odds updates, no target-dependent thresholds.

Project the old distribution onto the *observed* top-ten decision with minimum
forward KL. A censored observation is excluded, never treated as a zero. On
the common support compare the net effect under each old probabilistic head.
The gate is determined on a separate group of products.
"""
import numpy as np,time
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from v522_benchmark import OUT,ROOT,LOCAL,champion,record,ranks,difference,VIEWS
from choice_fusion import lookup
from fusion_benchmark import prior
from type_protection import transitions
CMD='python large_innovation.py && python projected_slate.py'
T=ROOT/'v531_innovation'

def project(p,inside):
    """KL(p||adjusted). Pool every violated order at a common probability.
    The derivative is monotone. Unchanged entries retain their original mass."""
    assert np.all(np.isfinite(p)) and (p>0).all()
    lo=np.where(inside,p,np.inf).min(1,keepdims=True)
    hi=np.where(~inside,p,0.).max(1,keepdims=True)
    lo=np.minimum(lo,hi)
    hi=np.where(inside.any(1,keepdims=True),hi,0.)
    for _ in range(44):
        t=(lo+hi)/2
        residual=np.where(inside,np.maximum(t-p,0.),np.minimum(t-p,0.)).sum(1,keepdims=True)
        lo=np.where(residual<0,t,lo)
        hi=np.where(residual>=0,t,hi)
    target=(lo+hi)/2
    out=np.where(inside,np.maximum(p,target),np.minimum(p,target))
    out=np.where(inside.any(1,keepdims=True),out,p)
    np.testing.assert_allclose(out.sum(1),p.sum(1),atol=2.e-9)
    return out

def match(base,p,utility):
    # Dummy columns encode keeping one's slot. True assignments must improve.
    out=base.copy()
    q=np.where((utility>0).any((1,2)))[0]
    for i in q:
        positive=np.flatnonzero((utility[i]>0).any(0))
        w=utility[i][:,positive]
        j,h=linear_sum_assignment(np.column_stack([w,np.zeros((5,5))]),maximize=True)
        ok=h<len(positive)
        j,h=j[ok],h[ok]
        ok=w[j,h]>0
        out[i,j[ok]+5]=p[i,positive[h[ok]]]
    assert (out[:,:5]==base[:,:5]).all()
    assert (np.diff(np.sort(out,1),axis=1)>0).all()
    return out

def check():
    p=np.array([[.15,.15,.3,.4],[.2,.5,.2,.1],[.1,.2,.3,.4]])
    mask=np.array([[1,1,0,0],[1,1,0,0],[0,0,0,0]],bool)
    np.testing.assert_allclose(project(p,mask),np.array([[.25]*4,p[1],p[2]]),atol=1.e-11)
    a=np.arange(10)[None,:]
    u=np.zeros((1,5,3))
    u[0,0,:2]=1.,.9
    u[0,1,0]=.8
    b=match(a,np.array([[13,14,15]]),u)
    assert (b[0,5:7]==[14,13]).all()
    assert np.array_equal(match(a,np.array([[13,14,15]]),0*u),a)

def intervention(base,heads,p,prev,post,delta):
    inside=(p[:,:,None]==base[:,None,:]).any(2)
    # The older two score sources are not independent. Each is required to
    # approve the new odds swap. A missing score always abstains.
    live=np.ones_like(inside)
    gain=np.full((len(p),5,p.shape[1]),np.inf)
    for logits in heads[1:]:
        prob=lookup(p,heads[0],logits)
        measured=(prob>0)&np.isfinite(prob)
        live&=measured
        # Exclude unmeasured scores from the projection and all assignments.
        old=project_masked(prob,inside,measured)
        new=np.log(np.where(measured,old,1.))+delta
        z=new[:,None,:]-lookup(base[:,5:],p,new)[:,:,None]
        gain=np.minimum(gain,z)
    eligible=(~inside&live)[:,None,:]&(lookup(base[:,5:],p,live.astype('f'))[:,:,None]==1)
    def gap(x):return x[:,None,:]-lookup(base[:,5:],p,x)[:,:,None]
    edge=np.minimum(gain,gap(post))
    potential=gap(delta)
    pre=np.exp(post-post.max(1,keepdims=True))
    # The conservative valuation also caps gains at the new evidence alone.
    utility=[]
    for g in (edge,np.minimum(edge,potential+np.minimum(gap(prev),0.))):
        valid=eligible&(potential>0)&np.isfinite(g)&(g>0)
        utility.append(pre[:,None,:]*(-np.expm1(-np.where(valid,g,0.))))
    return [match(base,p,u) for u in utility]

def project_masked(x,inside,m):
    # The projection can be solved by equal-width batches of measured rows.
    result=np.zeros_like(x)
    widths=m.sum(1)
    for width in np.unique(widths):
        if width==0:continue
        ids=np.where(widths==width)[0]
        rows,cols=np.where(m[ids]);rows=ids[rows]
        result[rows,cols]=project(x[rows,cols].reshape(-1,width),inside[rows,cols].reshape(-1,width)).ravel()
    return result

def run():
    check()
    if not (OUT/'v533_full_market.json').exists():
        print('No eligible conditional posterior',flush=True)
        return
    ids,g,a,_=champion()
    pred=[{},{}];stats=[{},{}]
    t=time.perf_counter()
    for v in VIEWS:
        z=np.load(T/f'posterior_{v}.npz')
        old=np.load(OUT/f'v485_joint_market_{v}.npz')
        assert np.array_equal(z['p'],old['p'])
        heads=prior(v,ids)
        bank=np.load(LOCAL/'witness.npz')[v+'_reference']
        p,s,delta=z['p'],z['post'],z['delta']
        np.testing.assert_allclose(s,old['s']+delta,atol=1.e-6)
        blocks=[[],[]]
        for i in range(0,len(g),384):
            sl=slice(i,i+384)
            out=intervention(a[v][sl],tuple(h[sl] for h in heads),p[sl],old['s'][sl],s[sl],delta[sl])
            for j,y in enumerate(out):blocks[j].append(y)
        for j,data in enumerate(blocks):
            y=np.vstack(data)
            pred[j][v]=y
            stats[j][v]=dict(types=transitions(g,bank,a[v],y),
                  count=np.bincount((a[v]!=y).sum(1),minlength=6).tolist())
    timing=dict(seconds=time.perf_counter()-t,scope='shared inference and optimal assignment')
    for j,key in enumerate(['v534_projection','v535_joint_floor']):
        record(key,pred[j],CMD,'KL order projection, robust multilateral changes'+
               (' with a blind posterior guard' if j else ''),timing,stats[j])
if __name__=='__main__':
    import sys
    with threadpool_limits(2):
        if '--check' in sys.argv:check()
        else:run()

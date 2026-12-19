"""v314. Reprice the full slate and the best 32 unselected common offers.
Both old judges must reverse their decision under the other-query evidence.
A high-demand product is never removed solely for appearing in other rows.
"""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from exchange_benchmark import current,OUT,VIEWS,log
from choice_fusion import lookup
from fusion_benchmark import prior

CMD='python availability_auction.py'
def exchange(base,heads,p,s,price):
    items,x,y=heads
    good=(x>0)&(y>0)&(items>=0)
    order=np.argsort(-np.where(good,x*y,-1.),1,kind='stable')
    raw=np.take_along_axis(items,order[:,:48],1)
    cand=np.stack([row[(row>=0)&~np.isin(row,b)][:32] for row,b in zip(raw,base)])
    m=np.column_stack([base,cand])
    adjust=lookup(m,p,price)
    independent=lookup(m,p,s-price)
    def diff(a):return a[:,None,10:]-a[:,:10,None]
    support=diff(independent)
    gap=-diff(adjust)
    cost=[]
    for a in (x,y):
        v=lookup(m,items,a)
        cost.append(-diff(np.log(np.where(v>0,v,np.nan))))
    # Only the amount needed to overcome BOTH priors counts, even when one
    # prior alone would have reversed the original slate already.
    hurdle=np.maximum(0.,np.maximum(*cost))
    surplus=gap-hurdle
    valid=np.isfinite(surplus)&(support>0)&(surplus>0)
    # Require more outside mass on an incumbent than unexplained vacancy.
    valid&=(adjust[:,:10,None]>np.log(2.))
    def apply(allow,utility):
        out=base.copy()
        a=np.where(allow,utility,-np.inf)
        for _ in range(10):
            i=np.flatnonzero(np.isfinite(a).any((1,2)))
            if not len(i):break
            j,k=np.divmod(a[i].reshape(len(i),-1).argmax(1),cand.shape[1])
            out[i,j]=cand[i,k]
            a[i,j,:]=-np.inf
            a[i,:,k]=-np.inf
        return out
    # A candidate needs both availability advantage and own-query evidence.
    # Rank competing exchanges by the smaller of their two improvements.
    utility=np.minimum(surplus,support)
    return apply(valid,utility),apply(valid&(np.arange(10)[None,:,None]>=5),utility)

def run():
    ids,g,m=current()
    results=[{},{}]
    t=time.perf_counter()
    info={}
    for v in VIEWS:
        p=np.load(OUT/f'panel_held_{v}.npz')['pool']
        s=np.load(OUT/f'utility_{v}.npz')['held']
        price=np.load(OUT/f'cavity_{v}.npz')['price']
        out=exchange(m[v],prior(v,ids),p,s,price)
        for y,z in zip(results,out):y[v]=z
        info[v]=dict(head=int((out[0][:,:5]!=m[v][:,:5]).sum()),tail=int((out[0][:,5:]!=m[v][:,5:]).sum()))
    seconds=time.perf_counter()-t
    for tag,y in zip(['all','tail'],results):
        log('v314_'+tag,y,CMD,'both judges and competitor-adjusted independent posterior, '+tag,
            dict(seconds=seconds,scope='both policies'),info)
if __name__=='__main__':
    with threadpool_limits(3):run()

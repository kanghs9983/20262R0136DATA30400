"""Within-reference reshuffle. Preserve allocations to unindexed products,
unpriced incumbents and the first five. No per-view thresholds.
Exploratory, motivated by the cold/warm asymmetry of v498.
"""
from slate_likelihood import predictions,lookup,CMD,OUT,LOCAL,VIEWS,champion,record,ranks,difference
from threadpoolctl import threadpool_limits
import numpy as np,time

def assign(base,k,f):
    u,x,y,z=(f[field] for field in ['u','x','y','z'])
    warm=(u<50000)&k[u.clip(max=49999)]
    good=k[base]&(lookup(base,u,y)>0)&(lookup(base,u,x)>0)
    good[:,:5]=False
    inside=(u[:,:,None]==base[:,None,:]).any(2)
    free=warm&~inside&(y>0)
    bids=np.where(free,z,-1.)
    cost=np.where(good,lookup(base,u,z),np.inf)
    # Maximizing summed posterior probability preserves every price tie.
    ins=np.argsort(-bids,1,kind='stable')[:,:5]
    rem=np.argsort(cost,1,kind='stable')[:,:5]
    win=np.take_along_axis(bids,ins,1)>np.take_along_axis(cost,rem,1)
    i,j=np.where(win)
    r=base.copy()
    r[i,rem[i,j]]=u[i,ins[i,j]]
    assert np.array_equal(k[r],k[base])
    assert (r[~good]==base[~good]).all()
    return r,dict(counts=np.bincount(win.sum(1),minlength=6).tolist(),exposed=int(good.sum()))
def run():
    ids,g,orig,_=champion()
    for name,anchor in [('v499_warm_support',orig),('v500_partition',np.load(OUT/'v486_joint_incumbent.npz'))]:
        if (OUT/(name+'.json')).exists():continue
        pred={};info={};t=time.perf_counter()
        for v in VIEWS:
            f=predictions(v,ids,'v485_joint_market')
            k=np.load(LOCAL/'witness.npz')[v+'_reference']
            b=anchor[v]
            r,d=assign(b,k,f)
            pred[v]=r
            info[v]=dict(**d,change=difference(ranks(r,g),ranks(b,g)))
        record(name,pred,CMD+' && python warm_likelihood.py',
            'Preserve cold and top five, partial choice allocation within reference slots',
            dict(seconds=time.perf_counter()-t,scope='cached conditional likelihood estimates'),info)
        print(info,flush=True)
if __name__=='__main__':
    with threadpool_limits(3):run()

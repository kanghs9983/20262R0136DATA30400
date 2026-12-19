"""Transfer a reference-only score using maxima from absent-product queries.
Hold catalog-only swaps and prior edits fixed. The calibration bank never
contains historical targets and no archived outputs enter null calibration."""
import numpy as np
import time
from threadpoolctl import threadpool_limits
from exchange_benchmark import OUT as EX,DIR,LOCAL,ROOT,N,DEV,VIEWS,current,ranks,log
from fusion_benchmark import prior
from audit_local_index import difference
from paired_market import gather

OUT=ROOT/'v361_policy'
CMD='python decoy_reference.py'
def paired(dev,v):
    if dev:
        f=np.load(EX/f'dev_{v}.npz')
        assert np.array_equal(f['rows'],np.arange(N,N+DEV))
        a,b=f['neural'],f['neural_score']
        c,d=f['tree'],f['tree_score']
        known=f['known']
    else:
        f=np.load(DIR/'matched/neural_bank.npz')
        z=np.load(DIR/'outside.npz')
        a,b=f[v],f[v+'_score']
        c,d=z[v+'_tree'],z[v+'_tree_score']
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
    assert known[a].all() and known[c].all()
    tree=gather(a,c,d)
    return a,b,tree,known

def calibrate(v):
    p,u,t,known=paired(True,v)
    g=np.load(LOCAL/'layout.npz')['gold']
    assert not np.intersect1d(g[N:N+DEV],g[N+DEV:]).size
    # No target assignment from a bank-positive query is used.
    decoy=~known[g[N:N+DEV]]
    assert decoy.sum()==400 and not (p[decoy]==g[N:N+DEV][decoy,None]).any()
    d=np.where(np.isfinite(t),np.minimum(u,t),-np.inf)[decoy]
    return np.sort(d.ravel()),np.sort(d.max(1))

def policy(old,anchor,heads,p,u,t,known,all_null,max_null):
    def tailcut(curve,x):
        return (1+len(curve)-np.searchsorted(curve,x,side='left'))/(1+len(curve))
    items=np.column_stack([anchor[:,5:],p])
    a,b=[gather(items,p,s) for s in (u,t)]
    z=np.minimum(a,b)
    strength=-np.log(tailcut(all_null,z))
    prob=tailcut(max_null,z[:,5:])
    keep=(anchor[:,5:]==old[:,5:])&known[anchor[:,5:]]
    free=~(p[:,:,None]==anchor[:,None,:]).any(2)
    def diff(x):return x[:,None,5:]-x[:,:5,None]
    valid=(keep[:,:,None]&free[:,None,:]&(diff(a)>0)&(diff(b)>0))
    gap=diff(strength)
    for score in heads[1:]:
        h=gather(items,heads[0],score)
        step=diff(np.log(np.where(h>0,h,np.nan)))
        gap=np.minimum(gap,diff(strength)+step)
    def exchange(ok):
        value=np.where(ok&(gap>0),gap,-np.inf)
        rows=np.flatnonzero(np.isfinite(value).any((1,2)))
        i,j=np.divmod(value.reshape(len(anchor),-1).argmax(1)[rows],p.shape[1])
        out=anchor.copy()
        out[rows,5+i]=p[rows,j]
        assert (known[out]==known[anchor]).all()
        assert np.array_equal(out[anchor!=old],anchor[anchor!=old])
        return out
    return exchange(valid),exchange(valid&(prob[:,None,:]<=.05)),prob

def run():
    ids,g,b=current()
    a=np.load(EX/'v361_edges.npz')
    keys=['v367_null','v368_extreme']
    out={k:{} for k in keys};info={k:{} for k in keys}
    start=time.perf_counter()
    for v in VIEWS:
        curves=calibrate(v)
        p,s,t,known=paired(False,v)
        h=prior(v,ids)
        x,y,prob=policy(b[v],a[v],h,p,s,t,known,*curves)
        np.savez(OUT/f'decoy_{v}.npz',null=curves[0],maxima=curves[1],prob=prob)
        for key,res in zip(keys,(x,y)):
            out[key][v]=res
            info[key][v]=dict(vs361=difference(ranks(res,g),ranks(a[v],g)),
                              changes=int((res!=a[v]).any(1).sum()))
    for key in keys:
        log(key,out[key],CMD,'Measured reference pair exchange with absent-bank control, '+key,
            dict(seconds=time.perf_counter()-start,scope='both reference policies using fixed held scores'),info[key])
        print(info[key])
if __name__=='__main__':
    with threadpool_limits(3):run()

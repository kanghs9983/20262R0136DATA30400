"""Do paired products *within a class* carry translational information?
Use category fixed effects to subtract the between-class covariance. Unlike
population ridge, only differences between buyers of sibling items can fit
the map. The counterfactual keeps the category, buyers and listings intact.
"""
import numpy as np
from scipy.linalg import solve
from aspect_probe import (DIR,examples,read,record,vote,verified,individual,
                           vectors,unit,design,N,threadpool_limits)
from aspect_title import read_title
from buyer_leaf import donors,allowed

def center(x,y):
    total=np.zeros((500,x.shape[1]),'f')
    np.add.at(total,y,x)
    mean=total/np.maximum(np.bincount(y,minlength=500)[:,None],1).astype('f')
    return x-mean[y],mean

def estimate(X,Y,leaf):
    dx,mx=center(X,leaf)
    dy,my=center(Y,leaf)
    perm=np.arange(len(X))
    rng=np.random.default_rng(304615)
    for j in np.unique(leaf):
        idx=rng.permutation(np.flatnonzero(leaf==j))
        perm[idx]=np.roll(idx,1)
    assert np.array_equal(leaf[perm],leaf)
    for a in (dx,dy):
        assert np.abs(center(a,leaf)[1]).max()<.0001
    A=dx.T@dx
    A.flat[::len(A)+1]+=4.
    w=solve(A,dx.T@np.concatenate([dy,dy[perm]],1),assume_a='pos')
    return np.split(w,2,axis=1),mx,my

def run():
    dst=DIR/'siblings.json'
    verified()
    if dst.exists():return read(dst)
    g,f,tr,b,h=design()
    cat=donors()
    arr=individual()[0]
    buyers=unit(unit(arr-arr[f[:N]==0].mean((0,1))).mean(1))
    trial=examples()
    all_q=np.concatenate([t[0] for t in trial])
    all_p=np.vstack([t[1] for t in trial])
    stats={}
    for name,d in [('body',vectors('passage',50000)),('title',read_title())]:
        d=unit(d-d.mean(0))
        for i in range(4):
            src=allowed((i,))
            ix=np.where(b[all_q]==i)[0]
            q,p=all_q[ix],all_p[ix]
            assert not np.intersect1d(g[src],g[q]).size and not np.isin(p,g[src]).any()
            (real,null),mx,my=estimate(d[g[src]],buyers[src],cat[src])
            x=buyers[q]
            y=d[p]
            # Estimate the most likely background only from buyer-side prototypes.
            match=(x@unit(my).T).argmax(1)
            def add(key,a):
                stats.setdefault(name+'_'+key,np.zeros(len(all_q)))[ix]=a[:,0]-a[:,1]
            def dot(t,z):return np.einsum('ij,ikj->ik',t,z)
            delta=x-my[match]
            description=y-mx[match,None]
            add('direct',dot(x,y))
            add('centroid',dot(unit(delta),unit(description)))
            for label,map0 in [('aligned',real),('placebo',null)]:
                pred=(description.reshape(-1,1024)@map0).reshape(y.shape)
                add(label,dot(delta,pred))
                add(label+'_cos',dot(unit(delta),unit(pred)))
                add(label+'_relative',dot(x,pred)-.5*(pred**2).sum(2))
    out={}
    split=np.arange(len(all_q))<len(trial[0][0])
    r=np.concatenate([t[2] for t in trial])
    for key,part in [('cold',split),('shared',~split)]:
        for tag,use in [(key,part),(key+'_mid',part&(r>20))]:
            tab={n:vote(all_q[use],v[use]) for n,v in stats.items()}
            print(tag,int(use.sum()),[round(v[0],3) for v in tab.values()],flush=True)
            out[tag]=tab
    return record(dst,out)
if __name__=='__main__':
    with threadpool_limits(3):run()

"""Full catalog E5 v1. Reranking labels never enter candidate generation.

v527 is the control without product labels. v528 estimates a hard-impostor
likelihood ratio on paired displacements. The difference of regularised
precision matrices is projected onto the positive cone to define a metric.
Each product uses an estimator that saw neither it nor its reviews.
"""
from pathlib import Path
import time,json
import numpy as np
from sklearn.preprocessing import normalize
from scipy.linalg import solve,eigh
from threadpoolctl import threadpool_limits
from v522_benchmark import N,DEV,ROOT,OUT,LOCAL,VIEWS,FOLDER,record,champion,difference,ranks
from e5_v1_test import read,C,REV,NAME
CMD='python fit_large_local.py && python large_geometry.py'
KEYS=('v527_centered','v528_impostor')

def original():
    spec=json.loads((C/'checked_v1.json').read_bytes())
    assert NAME==spec['large']=='intfloat/e5-large' and REV==spec['revision']
    m=np.load(C/'catalog.npz')
    d=m['d'];q=m['q']
    assert d.shape==(50000,1024) and q.shape==(4800,1024)
    return q,d

def search(x,y,k=300):
    out=[];val=[]
    for i in range(0,len(x),96):
        sim=x[i:i+96]@y.T
        idx=np.argpartition(-sim,k-1,axis=1)[:,:k]
        w=np.take_along_axis(sim,idx,1)
        order=np.argsort(-w,axis=1,kind='stable')
        out.append(np.take_along_axis(idx,order,1).astype('i'))
        val.append(np.take_along_axis(w,order,1))
    return np.vstack(out),np.vstack(val)

def stats(key,method,clock):
    z=np.load(FOLDER/f'{key}.npz')
    p=z['p'];base=np.load(C/'catalog.npz')['p']
    assert p.shape==base.shape==(4800,300) and p.min()>=0 and p.max()<50000
    assert (np.diff(np.sort(p,axis=1),axis=1)>0).all()
    _,g,a,_=champion()
    val=np.load(LOCAL/'layout.npz')['gold'][N:]
    assert np.array_equal(g,val[DEV:])
    r,b=ranks(p,val),ranks(base,val)
    report={}
    for name,sl in [('dev',slice(0,DEV)),('historical',slice(DEV,None))]:
        report[name]={k:dict(hits=int((r[sl]<=k).sum()),new=int(((r[sl]<=k)&(b[sl]>k)).sum()),
                lost=int(((r[sl]>k)&(b[sl]<=k)).sum())) for k in (10,100,200,300)}
        print(name,key,report[name][10],report[name][300],flush=True)
    for v in VIEWS:
        miss=ranks(a[v],g)>10
        old=ranks(np.load(OUT/'v485_joint_market.npz')[v],g)
        report[v]={k:dict(outside=int(((old>300)&miss&(r[DEV:]<=k)).sum()),
                  novel=int(((old>300)&miss&(r[DEV:]<=k)&(b[DEV:]>300)).sum()),
                  oracle=float(((old<=300)|(r[DEV:]<=k)).mean())) for k in (10,50,100,200,300)}
        print(v,key,report[v][300],flush=True)
    record(key,dict.fromkeys(VIEWS,p[DEV:]),CMD,method,clock,report)

def centered():
    key=KEYS[0]
    if (OUT/f'{key}.json').exists():return
    path=FOLDER/f'{key}.npz'
    if not path.exists():
        q,d=original()
        start=time.perf_counter()
        mu=d.mean(0)
        p,s=search(normalize(q-mu),normalize(d-mu))
        np.savez(path,p=p,s=s,mean=mu,seconds=time.perf_counter()-start)
    stats(key,'E5 v1 large using catalog-centred cosine on 50k items',
          dict(seconds=float(np.load(path)['seconds']),scope='cached original query/document embeddings'))

def hard_geometry(x,y):
    """x and y are aligned training rows only. No eval labels, no forced candidates."""
    true=x-y
    # Hard negative pairs come from the same fit cohort. Exclude the positive
    # and near-identical listings. Sample one at each of three similarity depths.
    top,_=search(x,y,32)
    valid=(top!=np.arange(len(x))[:,None])
    for i in range(0,len(x),128):
        sl=slice(i,i+128)
        valid[sl]&=np.einsum('ij,ikj->ik',y[sl],y[top[sl]])<.98
    rows=np.flatnonzero(valid.sum(1)>=16)
    idx=np.argsort(~valid[rows],axis=1,kind='stable')[:,[0,3,15]]
    rivals=top[rows[:,None],idx]
    assert (rivals!=rows[:,None]).all()
    def moment(a):return (a.T@a).astype('d')/len(a)
    pos=moment(true[rows])
    neg=sum(moment(x[rows]-y[j]) for j in rivals.T)/3
    # Common ridge scale keeps a direction from winning on sample noise alone.
    eye=np.eye(y.shape[1])
    ridge=np.trace(pos)/len(eye)
    def precision(c):return solve(c+ridge*eye,eye,assume_a='pos')
    lam,vec=eigh(precision(pos)-precision(neg))
    gain=np.maximum(lam,0)
    positive=(vec*gain)@vec.T
    # Identity is the isotropic prior. One effective dimension per ten fit pairs.
    noise=y.shape[1]/len(rows)
    w=positive/(np.trace(positive)/len(eye))
    return (eye+(w-eye)/(1+10*noise)).astype('f'),len(rows)

def route():
    g=np.load(LOCAL/'layout.npz')['gold']
    assert not np.intersect1d(g[:N],g[N:]).size and len(np.unique(g))==len(g)
    group=np.random.default_rng(304528).integers(4,size=50000)
    group[g[:N]]=np.load(LOCAL/'crossfit.npz')['fold']
    return g[:N],group

def metric():
    key=KEYS[1]
    if (OUT/f'{key}.json').exists():return
    g,group=route()
    train,encoding,peak=read('fit',N)
    q,d=original()
    out=[];times=[];inference=[]
    for k in range(4):
        dest=FOLDER/f'metric{k}.npz'
        docs=np.flatnonzero(group==k)
        take=np.flatnonzero(group[g]!=k)
        assert not np.intersect1d(g[take],docs).size
        if not dest.exists():
            t=time.perf_counter()
            mu=train[take].mean(0);c=d.mean(0)
            xt=normalize(train[take]-mu)
            yt=normalize(d[g[take]]-c)
            M,n=hard_geometry(xt,yt)
            seconds=time.perf_counter()-t
            start=time.perf_counter()
            # Expand negative half squared Mahalanobis distance as a dot
            # product with a document bias. Query constants are fold specific.
            x=normalize(q-mu);y=normalize(d[docs]-c)
            u=x@M;v=y@M
            X=np.column_stack([u,-.5*(x*u).sum(1),np.ones(len(x),'f')])
            Y=np.column_stack([y,np.ones(len(y),'f'),-.5*(y*v).sum(1)])
            p,s=search(X,Y)
            np.testing.assert_allclose(s[:8,0],-.5*np.einsum('ij,jk,ik->i',x[:8]-y[p[:8,0]],M,x[:8]-y[p[:8,0]]),atol=1e-5)
            np.savez(dest,p=docs[p].astype('i'),s=s,M=M,mu=mu,c=c,docs=docs,train=seconds,
                     inference=time.perf_counter()-start,n=n)
            print('omitted block',k,len(docs),'training cases',n,flush=True)
        z=np.load(dest)
        assert np.array_equal(z['docs'],docs)
        out.append((z['p'],z['s']))
        times.append(float(z['train']));inference.append(float(z['inference']))
    p,s=[np.column_stack(a) for a in zip(*out)]
    ix=np.argsort(-s,1,kind='stable')[:,:300]
    np.savez(FOLDER/f'{key}.npz',p=np.take_along_axis(p,ix,1),s=np.take_along_axis(s,ix,1),route=group)
    stats(key,'Distance metric from genuine and hard incorrect E5 v1 large pairs, product omitted',
          dict(seconds=sum(inference),train=sum(times)+encoding,peak=peak,fit_encoding=encoding,
               scope='four omitted metric fits and training encodings, cached gallery and evaluation queries'))

if __name__=='__main__':
    import sys
    with threadpool_limits(2):
        centered()
        if '--control' not in sys.argv:metric()

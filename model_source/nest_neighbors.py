"""Does the event pattern of other, similar training listings explain a tie?
No held queries or target-linked histories enter a neighbor distribution.
The pair screen is training-only. No dates are scored as identifiers."""
import numpy as np
from sklearn.preprocessing import normalize
from scope_residual import collect
from scope_fit import D,design,threadpool_limits
from scope_decision import record,read
from local_postings import OUT as L,field
from bridge_embed import R,N

def pairs():
    (q,p,k,_),s,_,_=collect('nested','race')
    g=design()[0]
    p=p[:,:50]
    event=p==g[q,None]
    y=event.argmax(1)
    rows=np.arange(len(q))
    warm=k[rows,y]
    delta=np.abs(s-s[rows,y,None])
    distance=np.where((k==warm[:,None])&~event,delta,np.inf)
    opponent=distance.argmin(1)
    rank=(s>s[rows,y,None]).sum(1)+1
    keep=event.any(1)&(rank>=6)&(distance.min(1)<.2)
    return q[keep],np.column_stack([g[q],p[rows,opponent]])[keep],warm[keep],rank[keep]

def gallery():
    m=field('title')+field('store')+.2*field('body')
    z=np.load(L/'layout.npz')
    m.data*=np.log((50001.)/(z['df'][m.indices]+.5))
    return normalize(m)

def sample(m,target,source):
    ids,inv=np.unique(target,return_inverse=True)
    index=[];values=[]
    donor=m[source].T.tocsr()
    for i in range(0,len(ids),128):
        sub=ids[i:i+128]
        score=(m[sub]@donor).toarray()
        score[sub[:,None]==source[None,:]]=-1
        idx=np.argpartition(-score,15,axis=1)[:,:16]
        index.append(idx)
        values.append(np.take_along_axis(score,idx,1))
    value=np.vstack(values)[inv.ravel()].reshape(*target.shape,16)
    where=np.vstack(index)[inv.ravel()].reshape(*target.shape,16)
    assert not (source[where]==target[...,None]).any()
    return value,where

def evidence(meta,obs,src,score,near):
    d=meta[src[near]]
    w=score.clip(0)**2
    w=w/w.sum(-1,keepdims=True).clip(.0001)
    tt=obs[:,None,None,:,None,0]-d[:,:,:,None,:,0]
    # Broad kernels only. Each source contributes five dates, without ordering.
    avg=lambda x:(x*w).sum(2)
    narrow=np.exp(-np.abs(tt)/120).mean((3,4))
    broad=np.exp(-np.abs(tt)/540).mean((3,4))
    age=d[:,:,:,:,0].mean(3)
    moment=obs[:,:,0].mean(1,keepdims=True)
    features={'local':avg(narrow),'broad':avg(broad),'mean':-np.abs(moment-avg(age)),
              'contrast':avg(narrow-broad*.5)}
    return features

def run():
    file=D/'neighbor_probe.json'
    if file.exists():return read(file)
    g,f,tr,b,h=design()
    q,p,warm,rank=pairs()
    z=np.load(R/'v332_family/local.npz')
    assert np.array_equal(z['g'][:N],g[:N])
    m=gallery()
    meta=z['meta'][:N]
    results={}
    for i in range(4):
        ix=np.flatnonzero(b[q]==i)
        allowed=np.flatnonzero((f==0)|((f<3)&(b!=i)))
        assert not np.isin(g[allowed],g[q[ix]]).any()
        score,near=sample(m,p[ix],g[allowed])
        rng=np.random.default_rng(304813+i)
        for key,src in [('true',allowed),('shuffled',rng.permutation(allowed))]:
            # Permute whole profiles in the control. In either arm mask the target itself.
            keep=g[src[near]]!=p[ix,:,None]
            out=evidence(meta,meta[q[ix]],src,score*keep,near)
            for name,val in out.items():
                results.setdefault(key+'_'+name,np.zeros(len(q)))[ix]=val[:,0]-val[:,1]
        results.setdefault('density',np.zeros(len(q)))[ix]=score[:,0].max(1)-score[:,1].max(1)
    metrics={}
    for role,sel in [('cold',~warm),('warm',warm)]:
        stats={}
        for lab,a in results.items():
            y=a[sel]
            accuracy=(y>0)+.5*(y==0)
            _,idx=np.unique(q[sel],return_inverse=True)
            se=np.linalg.norm(np.bincount(idx,weights=accuracy-accuracy.mean()))/len(y)
            stats[lab]=[float(accuracy.mean()),float(se),len(y)]
        metrics[role]=stats
        print(role,len(y),[(k,round(x[0],3)) for k,x in stats.items()])
    return record(file,metrics)
if __name__=='__main__':
    with threadpool_limits(2):run()

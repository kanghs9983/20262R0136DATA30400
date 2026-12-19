"""v241. Protect low-confidence exchanges using query-grouped uncertainty."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import softmax
from cold_capacity import OUT as PARENT,build,logs,VIEWS
from three_way_posterior import predict

OUT=PARENT.parent/"v241_cold_uncertainty"


def estimate(cases,index):
    x,y,ok=[np.vstack([c[k] for c in cases]) for k in ("x","match","valid")]
    ok &= ~np.vstack([c["known"] for c in cases])
    n=len(x)//2
    y=y&ok
    use=np.r_[index,index+n]
    pos=use[y[use].any(1)]
    # A mixed slate may expose the same label in both views. Cluster by product.
    assert (y.sum(1)<=1).all()
    mu,sd,beta=predict(x,y,ok,use,None,export=True)
    a=((x[pos]-mu)/sd).clip(-6,6)
    prob=softmax(np.where(ok[pos],a@beta,-np.inf),axis=1)
    mean=np.einsum("ij,ijk->ik",prob,a)
    resid=a-mean[:,None]
    flat=resid.reshape(-1,len(beta))
    h=flat.T@(flat*prob.reshape(-1,1))+10*np.eye(len(beta))
    grad=np.zeros((n,len(beta)))
    np.add.at(grad,pos%n,resid[y[pos]])
    inv=np.linalg.inv(h)
    cov=inv@(grad.T@grad)@inv
    return mu,sd,beta,cov


def safe(c,params):
    mu,sd,beta,cov=params
    x=((c["x"]-mu)/sd).clip(-6,6)
    score=x@beta
    ok=c["valid"]&~c["known"]
    result=c["anchor"].copy()
    put=np.argsort(-np.where(ok[:,5:],score[:,5:],-np.inf),axis=1,kind="stable")+5
    drop=np.argsort(np.where(c["protect"],np.inf,score[:,:5]),axis=1,kind="stable")
    rows=np.arange(len(put))
    for k in range(3):
        a,b=put[:,k],drop[:,k]
        diff=x[rows,a]-x[rows,b]
        se=np.sqrt(((diff@cov)*diff).sum(1).clip(min=0))
        use=np.flatnonzero(ok[rows,a]&~c["protect"][rows,b]&((diff@beta)>se))
        result[use,5+b[use]]=c["items"][use,a[use]]
    return result


def run():
    OUT.mkdir(exist_ok=True)
    qids,gold,cases,fold=build()
    results=[c["anchor"].copy() for c in cases]
    fit=infer=0.
    for k in range(4):
        t=time.perf_counter()
        params=estimate(cases,np.flatnonzero(fold!=k))
        np.savez(OUT/f"fold{k}.npz",mu=params[0],sd=params[1],beta=params[2],cov=params[3])
        fit+=time.perf_counter()-t
        t=time.perf_counter()
        for c,r in zip(cases,results):
            part={name:value[fold==k] for name,value in c.items()}
            r[fold==k]=safe(part,params)
        infer+=time.perf_counter()-t
    rows=[]
    for v,c,b in zip(VIEWS,cases,results):
        a=c["anchor"]
        possible=(a==gold[:,None]).any(1)|((c["match"][:,5:]&c["valid"][:,5:]).any(1)&(~c["protect"]).any(1))
        rows.append(("v241_uncertainty",v,a,b,possible))
    logs(OUT,rows,qids,gold,fold,"cold_uncertainty.py",fit,infer)


if __name__=="__main__":
    with threadpool_limits(3):
        run()

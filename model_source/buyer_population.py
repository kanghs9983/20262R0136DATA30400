"""Test predictive density under two buyer dependence assumptions.
Stage 1 catalog likelihood vs Stage 2 conditional evidence on natural nested offers.
"""
import sys
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from buyer_random_effects import D,FIT,OUT,TAGS,INDEX,design,sha,threadpool_limits
from repeat_buyer import panel
from study_registry import register
REPORT=D/'conditional.json'
GALLERY=D/'gallery.json'
CMD='python buyer_random_effects.py && python buyer_population.py'
def rare(r,base):
    return dict(n=len(r),hits=int((r<=10).sum()),new=int(((r<=10)&(base>10)).sum()),
                lost=int(((r>10)&(base<=10)).sum()),net=int((r<=10).sum()-(base<=10).sum()),
                r300=int((r<=300).sum()))
def fit(s,x,y,ok):
    # Measure residual predictive information beyond given prior scores.
    # No intercept, threshold or selection of weights on assessed requests.
    z=x/np.std(x[ok],axis=0).clip(.0001)
    base=np.where(ok,s,-1.e6)
    def fn(w):
        cost=base+z@w
        logp=cost-logsumexp(cost,axis=1,keepdims=True)
        return -(logp*y).sum()+.5*w@w,np.einsum('ij,ijk->k',np.exp(logp)-y,z)+w
    res=minimize(fn,np.zeros(x.shape[-1]),jac=True,method='L-BFGS-B',options={'ftol':1.e-11})
    assert res.success and np.isfinite(res.x).all()
    return res.x/np.std(x[ok],axis=0).clip(.0001)

def order(z,y,mask):
    s=np.where(mask,z,-1.e6)
    r=1+(-s).argsort(1,kind='stable').argsort(1,kind='stable')
    return np.where(y.any(1),(r*y).sum(1),601)
def run(check):
    g,_,tr,b,h=design()
    z=np.load(OUT)
    assert z['tags'].tolist()==TAGS and np.array_equal(tr,z['q'])
    assert z['fit']==sha(FIT)
    obj=np.load(FIT)
    assert not np.isin(g[tr],g[obj['donors']]).any()
    a=panel(0)
    sel=a['seq'][:np.count_nonzero(b[tr]!=0)]
    q=tr[sel];dom=h[q]
    assert np.array_equal(np.sort(q),tr[b[tr]!=0])
    p=np.load(INDEX)['p'][sel]
    assert np.unique(q).size==len(q)
    hot=z['top'][sel]
    assert np.all(np.diff(np.sort(hot,axis=2),axis=2)>0)
    hit=hot==g[q,None,None]
    rank=np.where(hit.any(2),1+hit.argmax(2),301).T
    miss=~(p[:,:300]==g[q,None]).any(1)
    audit={'model':sha(OUT)}
    for tag,r in zip(TAGS,rank):
        d=rare(r,rank[0])
        d.update(extra_300=int(((r<=300)&miss).sum()))
        audit[tag]=d
        print(tag,d,flush=True)
    reg=dict(q=q,command=CMD,compute=float(z['seconds']+obj['seconds']),peak=float(z['peak']),check=check)
    register(out=GALLERY,key='buyer_dgp_',scope='training_gallery',tags=TAGS,ranks=rank,width=300,notes=audit,**reg)
    ok=a['live'][:len(q)]
    y=(p==g[q,None])&ok
    assert y.sum(1).max()==1
    init=a['bids'][:len(q),:,1].astype('d')
    raw=z['scores'][sel].transpose(0,2,1).astype('d')
    options=[[0],[0,1],[0,2],[0,1,2]]
    labels=['initial','cosine','iid','repeated','both']
    observed=y.any(1)
    prob=np.zeros((len(labels),len(q)))
    r=[order(init,y,ok)]
    def score(z):
        s=np.where(ok,z,-1.e6)
        return (s*y).sum(1)-logsumexp(s,axis=1)*observed
    prob[0]=score(init)
    for j,cols in enumerate(options,1):
        values=np.full_like(init,np.nan)
        for group in np.unique(dom):
            learn=(dom==(group^1))&observed
            hold=dom==group
            assert not np.intersect1d(g[q[learn]],g[q[hold]]).size
            coef=fit(init[learn],raw[learn][:,:,cols],y[learn],ok[learn])
            values[hold]=init[hold]+raw[hold][:,:,cols]@coef
        assert np.isfinite(values).all()
        r.append(order(values,y,ok))
        prob[j]=score(values)

    summary={'source':sha(OUT)}
    for j,(name,pos) in enumerate(zip(labels,r)):
        d=rare(pos,r[0])
        change=(pos<=10).astype(int)-(r[0]<=10)
        d.update(gain=float((prob[j]-prob[0]).sum()),mid=int(((r[0]>10)&(r[0]<=50)&(pos<=10)).sum()),
                 by_group=[int(change[dom==u].sum()) for u in np.unique(dom)])
        summary[name]=d
        print(name,d['new'],d['lost'],d['mid'],round(d['gain'],2),d['by_group'],flush=True)
    summary['advance']=bool(min(summary['repeated'][k]-max(summary[t][k] for t in labels[:3])
        for k in ['hits','gain'])>0)
    summary['gain_vs_iid']=float((prob[3]-prob[2]).sum())
    print('advance',summary['advance'])
    register(out=REPORT,key='buyer_conditional_',scope='training_mirrors',tags=labels,
             ranks=np.stack(r),width=600,notes=summary,**reg)
if __name__=='__main__':
    with threadpool_limits(3):run('--verify' in sys.argv)

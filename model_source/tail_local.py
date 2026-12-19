"""Local replay and locked nested allocation. The accelerator never sees targets."""
import sys,time
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from tail_export import PACK,MAP,GPU,D,excess,folds,design,sha,save,V,threadpool_limits,commit
from tail_quadrature import kernels,integrate
from donor_seats import prepare,model,decide
from donor_link import pack
from marginal_panel import file,inputs
from marginal_choice import place
from token_links import base
from support_result import R,read,slate

OUT=D/'nested.npz'
TAGS=['combined','exponential','pareto']

def recover():
    a=np.load(MAP)
    t=np.load(GPU,allow_pickle=False)
    assert t['digest']==a['digest']==sha(PACK)
    x=np.load(PACK,allow_pickle=False)
    y=t['values']
    assert y.shape==(len(x),2,11) and np.isfinite(y).all()
    ix=np.r_[np.linspace(0,len(x)-1,16,dtype=int),x.max(1).argmax(),x.mean(1).argmin()]
    check=integrate(torch.from_numpy(x[ix].astype('d')),kernels('cpu')).numpy()
    np.testing.assert_allclose(check,y[ix],rtol=1e-5,atol=2.e-6)
    print('CPU replay',len(ix),'error',abs(check-y[ix]).max(),flush=True)
    key=a['lookup']
    assert np.array_equal(np.sort(key),np.arange(len(y)))
    return x[key].reshape(-1,2,19),y[key].reshape(-1,2,2,11).astype(float),a

def additions(v):
    # Coherent opposing marginal evidence and a shared status intercept.
    rank=v[:,0,:,1:]-v[:,1,:,1:][:,:,::-1]
    total=v[:,0,:,0]-v[:,1,:,0]
    assert (np.diff(rank,axis=2)<=1e-6).all()
    return np.stack([rank,np.broadcast_to(total[:,:,None],rank.shape)],3)

def fit(i,q,p,k,s,features,tabs):
    g,_,tr,b,h=design()
    assert np.array_equal(np.sort(q),np.repeat(tr[b[tr]!=i],2))
    assert not np.isin(g[q],g[tr[b[tr]==i]]).any()
    m=dict(np.load(model(i)))
    rows=[]
    for v,r in zip(V,np.split(np.arange(len(q)),2)):
        _,w,c,d,x,a=prepare(dict(q=q[r],p=p[r],k=k[r],s=s[r]),tabs[v])
        assert not np.isin(w,g[tr[b[tr]==i]]).any()
        odds=decide(m,d,x,a)[2]
        yes=w==g[q[r],None]
        no=c[:,::-1]==g[q[r],None]
        assert ((yes|no).sum(1)<=1).all()
        t,j=np.where(yes|no)
        rows.append((q[r[t]],yes[t,j],odds[t,j],features[r[t],:,j]))
    u,y,o,f=map(np.concatenate,zip(*rows))
    assert np.array_equal(np.sort(m['q']),np.sort(u))
    weights=[]
    for X in f.transpose(1,0,2):
        def objective(w):
            val=o+X@w
            return np.logaddexp(0.,val).sum()-val@y+16*w@w,X.T@(expit(val)-y)+32*w
        ans=minimize(objective,np.zeros(2),jac=True,method='L-BFGS-B',bounds=[(0.,None),(None,None)])
        assert ans.success
        weights.append(ans.x)
    print('fit',i,len(y),np.round(weights,4).ravel(),flush=True)
    return np.stack(weights)

def choose(n,q,p,k,z,params):
    _,_,tr,b,_=design()
    a=np.load(file(n))
    assert a['proof'].tolist()==inputs(n)
    o=np.load(base.dest(n))
    assert np.array_equal(q,np.tile(tr,2)) and np.array_equal(q,o['q']) and np.array_equal(q,a['q'])
    panel=np.load(slate(n))
    assert np.array_equal(p,panel['p']) and np.array_equal(k,panel['k'])
    cold=np.take_along_axis(p,np.argsort(-np.where(k,-np.inf,o['values'][0]),1,kind='stable')[:,:10],1)
    odds=a['odds']
    after=odds[:,None]+(z*params[b[q],:,None]).sum(3)
    values=np.concatenate([odds[None],after.transpose(1,0,2)])
    assert (np.diff(values,axis=-1)<=2e-6).all() and np.isfinite(values).all()
    size=(values>0).sum(2)
    pred=np.stack([place(a['w'],cold,o['active'],count) for count in size])
    assert np.array_equal(pred[0],o['pred'][0])
    return pred,size,a['w'],cold

def run(verify):
    start=time.perf_counter()
    x,z,a=recover()
    params=[]
    tabs={v:pack(v) for v in V}
    info={}
    seen=0
    for ix,(n,q,p,k,s) in enumerate(folds()):
        j=seen+len(q)
        assert n==a['names'][ix] and len(q)==a['counts'][ix]
        np.testing.assert_array_equal(x[seen:j],excess(s,k).astype('f2'))
        extra=additions(z[seen:j])
        seen=j
        if n.isnumeric():
            params.append(fit(int(n),q,p,k,s,extra,tabs))
            trained=time.perf_counter()
        else:
            pred,size,w,c=choose(n,q,p,k,extra,np.stack(params))
            for key,val in zip(['pred','count','warm','cold'],[pred,size,w,c]):
                info[n+'_'+key]=val
            info['q']=q
            print(n,'changes',(size!=size[0]).sum(1),flush=True)
    assert seen==len(x)
    info.update(params=np.stack(params),tags=TAGS,packet=sha(PACK),result=sha(GPU))
    if OUT.exists():
        old=np.load(OUT)
        for key,val in info.items():
            if key=='params':np.testing.assert_allclose(old[key],val,atol=1e-7)
            else:np.testing.assert_array_equal(old[key],val)
    else:
        assert not verify
        save(OUT,**info,fit=trained-start,apply=time.perf_counter()-trained,commit=commit())

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--verify' in sys.argv)

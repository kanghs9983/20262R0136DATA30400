"""Cross-fitted prior from review-bearing fit products vs a uniform catalog.

The partition function integrates over the catalog. There are no negative
labels, and availability itself is never an inference feature. Predict each
product only using a model which omitted it from both distributions.
"""
import json,numpy as np,time
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from scipy import sparse as sp
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from local_postings import field,OUT as L,N,DEV
ROOT=L.parent
OUT=ROOT/'v479_population'
OUT.mkdir(exist_ok=True)
CMD='python population_prior.py'
def design():
    f=OUT/'catalog.npz'
    if f.exists():return sp.load_npz(f)
    parts=[];shape=[]
    z=np.load(L/'layout.npz')
    for name in ['title','store','body']:
        a=field(name)
        length=np.diff(a.indptr)
        df=a.getnnz(0)
        good=(df>=12)&(df<=10000)
        parts.append(normalize(a[:,good]))
        shape.append(np.log1p(length))
        shape.append((length==0).astype('f'))
        for mass in [np.log1p(df),*z['meta'].T]:
            total=np.bincount(np.repeat(np.arange(50000),length),weights=mass[a.indices],minlength=50000)
            shape.append(total/np.maximum(1,length))
    h=np.column_stack(shape)
    h=((h-h.mean(0))/(.01+h.std(0))).clip(-4,4)
    # Smooth length, vocabulary and specificity effects, plus common words.
    x=sp.hstack([*parts,sp.csr_matrix(np.column_stack([h,h*h])*.12)],format='csr',dtype=np.float32)
    sp.save_npz(f,x,compressed=False)
    return x
def solve(x,positive):
    # Log-linear density-ratio estimation. Scores are identifiable up to
    # an additive constant, so restore the unit population mean at prediction.
    target=np.asarray(x[positive].sum(0)).ravel()
    def fun(w):
        s=x@w
        v=logsumexp(s)
        grad=x.T@(len(positive)*np.exp(s-v))-target+4*w
        return len(positive)*v-target@w+2*w@w,grad
    opt=minimize(fun,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options={'maxiter':48})
    assert np.isfinite(opt.x).all()
    return opt.x,opt.nit,float(np.linalg.norm(opt.jac))
def learn():
    dest=OUT/'model.npz'
    if dest.exists():return
    t=time.perf_counter()
    x=design().astype('d')
    # Only fit associations. The validation vector is not loaded in this procedure.
    train=np.load(L/'layout.npz')['gold'][:N]
    marked=np.zeros(50000,bool);marked[train]=True
    rng=np.random.default_rng(304479)
    fold=rng.permutation(np.arange(50000)%5)
    odds=np.zeros((50000,2),'f')
    iters=[]
    for k in range(5):
        a=fold!=k
        seen=np.flatnonzero(marked[a])
        assert not np.intersect1d(np.flatnonzero(~a),np.flatnonzero(a)[seen]).size
        u=x[a]
        for j,b in enumerate([rng.choice(len(a.nonzero()[0]),len(seen),replace=False),seen]):
            w,n,norm=solve(u,b)
            raw=x[~a]@w
            odds[~a,j]=raw-logsumexp(raw)+np.log(len(raw))
            iters.append((n,norm))
        print('omitted catalog block',k,round(time.perf_counter()-t,1),flush=True)
    np.savez(dest,odds=odds,fit=iters,fold=fold,seconds=time.perf_counter()-t)
def run():
    learn()
    from omitted_gate import VIEWS,G,evaluate
    from reverse_audit import transfer
    from sklearn.metrics import roc_auc_score
    z=np.load(OUT/'model.npz')
    gain=[];aux=[]
    for j,key in enumerate(['v479_shuffle','v480_population']):
        a=z['odds'][:,j]
        ix=np.arange(50000)
        ok=~np.isin(ix,G[:N])
        # Only a development diagnostic. Other catalog items are unlabeled.
        g=G[N:N+DEV]
        info=dict(mean_lift=float(a[g].mean()-logsumexp(a[ok])+np.log(ok.sum())),
                  fit_auc=float(roc_auc_score(np.isin(ix,G[:N]),a)),
                  dev_vs_unlabeled_auc=float(roc_auc_score(np.isin(ix[ok],g),a[ok])))
        print(key,info,flush=True)
        def fn(p,q,k,v,dev):
            return a[p,None]
        b=evaluate(key,fn,CMD,'Population density ratio, '+('matched random control' if j==0 else 'observed training products'),
                   train=float(z['seconds']),bundle=True,extra=info)
        gain.append(info['mean_lift']);aux.append(b)
    if gain[1]>max(gain[0],0.) and b['transfer'] and all(
            b['stats'][v]['log_gain']>aux[0]['stats'][v]['log_gain'] for v in VIEWS):
        transfer('v481_population_market',key,fn,CMD,'Cross-fitted product population prior')
if __name__=='__main__':
    with threadpool_limits(3):run()

"""Freeze task-only candidate rows and allowed V1 scores. No legacy heads or held outcomes."""
from pathlib import Path
import json,time,hashlib
import numpy as np
from sklearn.preprocessing import normalize
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from claim_roles import D,L,N,R,SEED
import pinned_e5_large as v1

VIEWS=('main','alternate')
def sha(f):
    with Path(f).open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def save(f,**values):
    dest=D/(f+'.npz')
    assert not dest.exists()
    tmp=dest.with_suffix('.part.npz')
    np.savez(tmp,**values)
    tmp.rename(dest)

def data():
    z=np.load(L/'layout.npz')
    y=z['gold']
    assert len(y)==len(np.unique(y))==19999
    cats={r['query_id']:r['category_path'] for r in json.loads(Path('data/train_gold.json').read_bytes())}
    leaf=np.unique([cats[a] for a in z['qids'][:N]],return_inverse=True)[1]
    return y[:N+800],leaf

def verified():
    cfg=json.loads((v1.OUT/'checked_v1.json').read_bytes())
    assert cfg['large']==v1.NAME=='intfloat/e5-large' and cfg['revision']==v1.REV
    assert cfg['verified_large']==v1.FILES['model.safetensors'][1]
    v1.verify()
    receipt=json.loads(Path('releases/v649_protected_origin/submission_check.json').read_bytes())
    assert sha(receipt['submission'])==receipt['sha256']['submission']
    return receipt['sha256']['submission']

def vectors(source,n):
    x=np.empty((n,1024),'f')
    seen=np.zeros(n,bool)
    for path in (v1.OUT/source).glob('*.npz'):
        a=np.load(path)
        assert str(a['revision'])==v1.REV
        mask=a['ix']<n
        ix=a['ix'][mask]
        assert (ix>=0).all() and len(ix)==len(np.unique(ix)) and not seen[ix].any()
        if len(ix):x[ix]=a['x'][mask]
        seen[ix]=True
    assert seen.all()
    assert np.max(abs(np.linalg.norm(x,axis=1)-1))<.001
    return normalize(x)

def gather(q,d,p):
    return np.vstack([np.einsum('ij,ikj->ik',q[i:i+48],d[p[i:i+48]]) for i in range(0,len(q),48)])

def standard(x):
    return ((x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1.e-5)).clip(-6,6)

def centering(labels,x):
    avg=np.zeros((int(labels.max())+1,x.shape[1]),dtype='f')
    np.add.at(avg,labels,x)
    return x-avg[labels]/np.bincount(labels)[labels,None].astype('f')

def effect(train,leaf,y,Q,M,rows,p,seed):
    # Train on catalog-review links only. Equal regularisation in all contrasts.
    r=Q[train]; d=M[y[train]]
    l=leaf[train]
    x=normalize(r-r.mean(0)); v=normalize(d-d.mean(0))
    a,b=centering(l,x),centering(l,v)
    random=np.random.default_rng(seed)
    perm=np.arange(len(l))
    for j in np.unique(l):
        t=random.permutation(np.flatnonzero(l==j))
        if len(t)>1:perm[t]=np.roll(t,1)
    assert np.array_equal(l,l[perm])
    F=normalize(Q[rows]-r.mean(0))
    H=normalize(M-d.mean(0))
    # Estimate conditional means with and without subtracting the source leaf.
    def predict(u,v):
        gram=u.T@u
        gram.flat[::len(gram)+1]+=np.trace(gram)/len(gram)
        return gather(normalize(F@np.linalg.solve(gram,u.T@v)),H,p)
    return np.stack([gather(F,H,p),predict(x,v),predict(a,b),predict(a,b[perm])],2)

def estimate(x,base,target,reg=12):
    keep=target.any(1)
    a=x[keep].astype('d');y=target[keep];b=base[keep].astype('d')
    def objective(w):
        z=b+a@w
        return (logsumexp(z,axis=1).sum()-z[y].sum()+reg*w@w/2,
                np.einsum('ij,ijk->k',softmax(z,axis=1)-y,a)+reg*w)
    fit=minimize(objective,np.zeros(x.shape[2]),jac=True,method='L-BFGS-B')
    assert fit.success
    return fit.x

def historical_control():
    """Recreate the stored v375 conversion explicitly, without the old padding alias."""
    from consent_fusion import features
    p,f,e,x=[np.vstack(v) for v in zip(*[features(True,v) for v in VIEWS])]
    b=np.load(R/'v405_comparisons/control.npz')
    assert np.array_equal(b['p'],p)
    h=np.load(R/'v310_exchange/weights.npz')
    c=np.load(R/'v361_policy/conditional.npz')
    u=np.load(R/'v390_emission/full/coefficients.npz')
    assert np.array_equal(h['fold'],b['fold']) and np.array_equal(h['fold'][:800],h['fold'][800:])
    from conditional_era import panel
    old=e
    e=np.vstack([panel(True,v,precise=True)[2] for v in VIEWS])
    assert np.array_equal(old[:,:,2],np.trunc(e[:,:,2]))
    diffs=[]
    for j,base in enumerate(b['bases']):
        def combine(v):
            return f@h['fold_weights'][j]+v@c['weights'][j]+x@u['folds'][j]
        replay=combine(old)
        np.testing.assert_allclose(base,replay,atol=1e-6,rtol=0)
        now=combine(e)
        ev=h['fold']==j
        diffs.append(dict(replay_max=float(abs(base-replay).max()),float_max=float(abs(base-now).max()),
                          changed_cells=int((abs(base[ev]-now[ev])>1e-6).sum()),
                          changed_slates=int((np.sort((-base[ev]).argsort(axis=1)[:,:10],axis=1)!=
                              np.sort((-now[ev]).argsort(axis=1)[:,:10],axis=1)).any(1).sum())))
    return b,diffs

def build():
    start=time.perf_counter()
    digest=verified()
    if (D/'sources.json').exists():return
    y,leaf=data()
    Q=np.vstack((vectors('fit',N),vectors('query',800)))
    M=vectors('passage',50000)
    assert np.allclose(M,np.load(v1.OUT/'catalog.npz')['d'],atol=2e-6)
    fold=np.load(L/'crossfit.npz')['fold']
    dup=np.load(R/'v319_cohorts/dups.npy')[:N]
    times={}
    for j in range(4):
        name='natural'+str(j)
        if (D/(name+'.npz')).exists():continue
        t=time.perf_counter()
        f=np.load(R/f'v319_cohorts/market{j}.npz')
        rx=np.flatnonzero(fold==j)
        assert np.array_equal(f['take'][800:],rx)
        # Ignore choice*.npz. Their probability slopes used the development responses.
        rows=rx[~dup[rx]]
        p=f['p0'][800:][~dup[rx]]
        raw=f['s0'][800:][~dup[rx]]
        tr=np.flatnonzero((fold!=j)&~dup)
        assert not np.intersect1d(y[rows],y[tr]).size
        assert p.min()>=0 and p.max()<50000 and (np.diff(np.sort(p),axis=1)>0).all()
        part=np.random.default_rng(SEED+j).permutation(len(rows))%2
        geo=effect(tr,leaf,y,Q,M,rows,p,SEED+j)
        a,b=raw.transpose(2,0,1)
        x=standard(np.dstack([a,np.log1p(b),np.sqrt(b),a*np.log1p(b),geo[:,:,:2]]))
        save(name,rows=rows,p=p,part=part,x=x,sub=standard(geo[:,:,2:]))
        times[name]=time.perf_counter()-t
        print(name,len(rows),round(times[name],1),flush=True)
    # Common strong path. The same nominees as the v649 auction, no final heads.
    common,_=historical_control()
    p,outer,A=common['p'],common['fold'],common['bases']
    assert np.array_equal(outer[:800],outer[800:])
    np.testing.assert_allclose(A[outer,np.arange(len(p))],common['old'],atol=1.e-5)
    parts=[];extra=[]
    for idx,v in enumerate(VIEWS):
        sl=slice(800*idx,800*(idx+1))
        z=np.load(R/f'v310_exchange/panel_dev_{v}.npz')
        assert np.array_equal(z['pool'],p[sl])
        k=np.load(R/f'v310_exchange/dev_{v}.npz')['known'][p[sl]]
        assert np.array_equal(z['x'][:,:,0],k)
        parts.append(k)
        m=np.load(R/f'v529_views/channels_{v}.npz')
        assert np.array_equal(m['p'][:800],p[sl])
        # Only original E5 v1 aggregate and individual views. Skip every derived reader.
        extra.append(m['x'][:800,:,[0,2,3,4,5,6,7]])
    known=np.vstack(parts)
    assert np.array_equal(p,np.load(R/'v670_survival/controls.npz')['p'])
    gold=np.tile(y[N:],2)
    assert not np.isin(p[~known],y[:N]).any()
    # Recompute representation for all development candidates with no historical query.
    rows=np.tile(np.arange(N,N+800),2)
    sub=effect(np.flatnonzero(~dup),leaf,y,Q,M,rows,p,SEED+4)
    X=standard(np.concatenate((np.vstack(extra),sub[:,:,:2]),axis=2))
    assert np.isfinite(X).all()
    X=np.concatenate([X*f[:,:,None] for f in (known,~known)],2)
    prior=[]
    for j,b in enumerate(A):
        fit=outer!=j
        assert not np.intersect1d(gold[fit],gold[~fit]).size
        w=estimate(X[fit],b[fit],p[fit]==gold[fit,None],24)
        prior.append(b+X@w)
    if not (D/'anchor.npz').exists():
        save('anchor',p=p,k=known,s=np.array(prior),fold=outer,rows=rows,sub=standard(sub[:,:,2:]))
    rec=dict(model=v1.NAME,revision=v1.REV,v649=digest,seconds=time.perf_counter()-start,
             training_products=int((~dup).sum()),excluded=int(dup.sum()),times=times,
             frozen={n:sha(D/(n+'.npz')) for n in ['natural'+str(j) for j in range(4)]+['anchor']})
    (D/'sources.json').write_text(json.dumps(rec,indent=2),encoding='utf8')
    print('source checks',rec['training_products'],rec['excluded'],round(rec['seconds'],1))

if __name__=='__main__':
    with threadpool_limits(4):build()

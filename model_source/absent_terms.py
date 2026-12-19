"""v390. Predict what is likely to be mentioned before reading a query.
All four product groups take turns as independent term statistics, fitting
and out-of-sample emission targets. Match credits and omissions stay separate.
"""
import numpy as np, lightgbm as lgb, time,json
from scipy import sparse as sp
from threadpoolctl import threadpool_limits
from local_postings import matrix,N,DEV,OUT as LOCAL
from exchange_benchmark import ROOT
OUT=ROOT/'v390_emission'
OUT.mkdir(exist_ok=True)
Z=np.load(LOCAL/'layout.npz')
G=Z['gold']
assert len(np.unique(G))==len(G)

def train():
    dest=OUT/'parameters.npz'
    if dest.exists():return
    t=time.perf_counter()
    fold=np.load(LOCAL/'crossfit.npz')['fold']
    q=matrix('q')[:N]
    title=matrix('title');store=matrix('store')
    a=(title+store).tocsr()
    a.sort_indices()
    i,j=a.nonzero()
    assert np.array_equal(a.indices,j)
    inv=np.full(50000,-1,'i');inv[G[:N]]=np.arange(N)
    rng=np.random.default_rng(304390)
    group=rng.integers(4,size=50000)
    group[G[:N]]=fold
    assert len(fold)==N and q.shape[0]==N
    length=np.diff(a.indptr)
    body=matrix('body')
    base=np.column_stack([Z['meta'][j],np.log1p(Z['df'][j]),np.log1p(a.getnnz(axis=0)[j]),
                         length[i],np.diff(body.indptr)[i],title[i,j].A1,body[i,j].A1,
                         store[i,j].A1,a.data/np.maximum(length[i],1)]).astype('f')
    del body,title,store
    y=np.zeros(len(i),bool)
    train=inv[i]>=0
    y[train]=q[inv[i[train]],j[train]].A1>0
    p1=np.zeros(len(i),'f');p0=np.zeros(len(i),'f')
    start=time.perf_counter()
    durations=[];cal=[]
    for k in range(4):
        held=group[i]==k
        fit=train&(group[i]==(k+1)%4)
        ref=np.flatnonzero((fold!=k)&(fold!=(k+1)%4))
        prior=train&~held&~fit
        assert np.isin(inv[i[prior]],ref).all() and not np.intersect1d(i[held],G[ref]).size
        # Estimate item-specific exposure vs the marginal frequency in unrelated reviews.
        total=np.bincount(j[prior],minlength=q.shape[1])[j]
        mentions=np.bincount(j[prior&y],minlength=q.shape[1])[j]
        freq=q[ref].getnnz(axis=0)[j]
        bg=((freq-mentions+.5)/(len(ref)-total+1.)).clip(.00001,.9999)
        x=np.column_stack([base,total,mentions,bg,(mentions+3*bg)/(total+3),
                           (mentions+.5)/(total+1),freq]).astype('f')
        model=lgb.LGBMClassifier(n_estimators=90,num_leaves=27,min_child_samples=160,
                reg_lambda=5.,learning_rate=.08,max_bin=127,random_state=304390,
                deterministic=True,n_jobs=5,verbosity=-1,force_col_wise=True)
        t0=time.perf_counter()
        model.fit(x[fit],y[fit])
        t1=time.perf_counter()
        p1[held]=model.booster_.predict(x[held],num_threads=5)
        p0[held]=bg[held]
        durations.append([t1-t0,time.perf_counter()-t1])
        model.booster_.save_model(str(OUT/f'emit{k}.txt'))
        sample=held&train
        cal.append([float(y[sample].mean()),float(p1[sample].mean()),
                    float(np.mean((y[sample]-p1[sample])**2)),float(np.mean((y[sample]-p0[sample])**2))])
        print('omitted term calibration',k,np.round(cal[-1],4),flush=True)
    # Positive log evidence for a match. Negative evidence for an expected word omitted.
    # Damp correlated bigrams and avoid hard exclusions.
    assert (p1>0).all() and (p0>0).all()
    p1=p1.clip(1e-5,.995)
    atten=1.-.65*base[:,0]
    loss=(np.log1p(-p0)-np.log1p(-p1)).clip(0,3)*atten
    gain=np.log(p1/p0).clip(0,8)*atten
    for key,value in [('loss',loss),('gain',gain)]:
        r=a.copy()
        r.data=value.astype('f')
        r.eliminate_zeros()
        sp.save_npz(OUT/(key+'.npz'),r,compressed=False)
    np.savez(dest,cal=cal,group=group,len=length,prep=start-t,train=np.sum(durations,0)[0],
             seconds=time.perf_counter()-start-np.sum(durations,0)[0])

class Emissions:
    def __init__(self):
        self.q=matrix('q')
        self.q.data.fill(1.)
        self.loss,self.gain=[sp.load_npz(OUT/(s+'.npz')) for s in ('loss','gain')]
        self.mass=self.loss.sum(1).A1
        # Length-only control for verbose titles, estimated without any gold.
        length=np.load(OUT/'parameters.npz')['len']
        self.length=length
        self.norm=np.sqrt(1+length/24.)
    def __call__(self,p,q):
        assert p.min()>=0 and p.max()<50000
        file=None
        # Restrict the sparse dot to the actual nominees. Rows have sorted indices.
        out=[]
        for start in range(0,len(p),64):
            sl=slice(start,start+64)
            a=p[sl].ravel()
            v=self.q[q[sl]]
            block=[]
            for matrix_ in (self.loss,self.gain):
                m=matrix_[a]
                j=np.repeat(np.arange(len(a))//p.shape[1],np.diff(m.indptr))
                ok=v[j,m.indices].A1
                rows=np.repeat(np.arange(len(a)),np.diff(m.indptr))
                block.append(np.bincount(rows,weights=m.data*ok,minlength=len(a)).reshape(p[sl].shape))
            out.append(np.stack(block,2))
        hit,gain=np.concatenate(out).transpose(2,0,1)
        missing=np.maximum(0.,self.mass[p]-hit)
        return np.stack([gain/self.norm[p],-missing/self.norm[p]],2)
if __name__=='__main__':
    with threadpool_limits(4):train()

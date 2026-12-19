"""Score reference candidates against their actual catalog descriptions as a second witness.
Only the two query slots may supply query terms. No archived features enter this module.
"""
import time
import numpy as np
import lightgbm as lgb
from paired_vectors import DEST
from local_history import SLOTS,OUT,N,H
from local_postings import matrix
from local_matches import matches
from local_teacher import pool_features

def build():
    rev=matrix('rev').astype(np.int64)
    ptr=matrix('ptr')
    post=np.load(OUT/'post.npy',mmap_mode='r')
    length=np.log1p(np.diff(ptr.indptr))
    fold=np.load(OUT/'crossfit.npz')['fold']
    for n,(v,(left,right)) in enumerate(SLOTS.items()):
        assert not set(left)&set(right)
        q=sum(rev[j::5] for j in left).tocsr()
        for name in ['fit','eval']:
            out=DEST/f'catalog_{v}_{name}.npz'
            if out.exists():continue
            start=time.perf_counter()
            z=np.load(DEST/f'bank_{v}_{name}.npz')
            p=z['pool']
            i=z['query']
            assert (i<N).all() if name=='fit' else np.array_equal(i,np.arange(H,H+4000))
            blocks=[pool_features(post,j,u,c,d,length) for j,u,c,d in matches(q[i],ptr,p,0)]
            f=np.concatenate(blocks).reshape(*p.shape,-1)
            sim=np.empty(p.shape,'f')
            k=fold[i] if name=='fit' else np.full(len(i),4)
            for group in np.unique(k):
                vectors=np.load(DEST/f'vectors{group}.npz')
                sub=np.flatnonzero(k==group)
                assert np.isin(i[sub],vectors['ev']).all()
                doc=vectors['docs'].astype('f')
                query=vectors['q'][:,1+2*n].astype('f')
                for rows in np.array_split(sub,20):
                    sim[rows]=np.einsum('ij,ikj->ik',query[i[rows]],doc[p[rows]])
            assert np.isfinite(f).all() and np.isfinite(sim).all()
            np.savez(out,x=np.concatenate([f,sim[:,:,None]],2),seconds=time.perf_counter()-start)
            print(v,name,round(time.perf_counter()-start,2),flush=True)

def load(v,name):
    z=np.load(DEST/f'bank_{v}_{name}.npz')
    extra=np.load(DEST/f'catalog_{v}_{name}.npz')
    return z,np.concatenate([z['x'],extra['x']],axis=2)

def fit():
    dst=DEST/'grounded.npz'
    if dst.exists():return
    build()
    g=np.load(OUT/'layout.npz')['gold'][:N]
    t=time.perf_counter()
    xs=[];ys=[];ix=[]
    for v in SLOTS:
        z,x=load(v,'fit')
        mask=z['valid']
        assert np.isin(z['pool'],g).all()
        ix.extend(z['query'])
        xs.append(x[mask]);ys.append((z['pool']==g[z['query'],None])[mask])
    assert np.array_equal(np.sort(ix),np.arange(N))
    model=lgb.LGBMClassifier(n_estimators=155,max_bin=127,learning_rate=.07,num_leaves=27,
           min_child_samples=85,reg_lambda=5,n_jobs=6,random_state=304268,force_col_wise=True,verbosity=-1)
    model.fit(np.vstack(xs),np.concatenate(ys))
    model.booster_.save_model(str(DEST/'grounded.txt'))
    train=time.perf_counter()-t
    t=time.perf_counter()
    result={}
    for v in SLOTS:
        z,x=load(v,'eval')
        raw=model.booster_.predict(x.reshape(-1,x.shape[2]),raw_score=True,num_threads=6).reshape(x.shape[:2])
        raw[~z['valid']]=-np.inf
        order=np.argsort(-raw,axis=1,kind='stable')[:,:64]
        result[v]=np.take_along_axis(z['pool'],order,1)
        result[v+'_score']=np.take_along_axis(raw,order,1)
        assert np.isfinite(result[v+'_score']).all()
    np.savez(dst,**result,train=train,seconds=time.perf_counter()-t)
    print('trained',round(train,2),flush=True)

if __name__=='__main__':fit()

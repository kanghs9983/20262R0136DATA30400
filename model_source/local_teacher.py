"""A privileged whole-pair teacher. Out-of-fold soft labels stay on this machine."""
import time
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
from local_matches import matches,K
from local_postings import OUT,N,DEV,matrix

def pool_features(post,idx,n,counts,docs,length):
    r=np.repeat(np.arange(len(docs),dtype='i'),counts)
    m=len(docs)
    f=post[idx]
    idf=f[:,0]
    def total(x):
        return np.bincount(r,weights=x,minlength=m).astype('f')
    def best(x):
        a=np.zeros(m,'f')
        np.maximum.at(a,r,x)
        return a
    feat=[counts,length[docs],total(n),best(n),total(idf),best(idf),total(idf**2),
          total(idf*(1-f[:,1]*.6)*np.sqrt(n)),total(f[:,13]),total(f[:,14])]
    for mask in (f[:,4]>0,f[:,5]>0,f[:,6]>0,f[:,2]>0,f[:,1]>0,n>=2,n>=3):
        b=idf*mask
        feat.extend([total(mask),total(b),best(b),total(n*b),best(n*b)])
    for col in range(3):
        tf=f[:,4+col]
        z=(tf>0)*(1-f[:,10+col])
        feat.extend([total(z),best(z),total(z*n),total(tf*idf),total(tf*idf*n),best(f[:,7+col]*(tf>0))])
    return np.stack(feat,axis=1).astype('f')

def features(post,idx,n,counts,docs,length):
    ptr=np.r_[0,np.cumsum(counts)]
    parts=[]
    for a in range(0,len(docs),16384):
        b=min(a+16384,len(docs))
        s=slice(ptr[a],ptr[b])
        parts.append(pool_features(post,idx[s],n[s],counts[a:b],docs[a:b],length))
    return np.vstack(parts)

def score_features(pool,start):
    post=np.load(OUT/'post.npy',mmap_mode='r')
    ptr=matrix('ptr')
    length=np.log1p(np.diff(ptr.indptr))
    return np.vstack([pool_features(post,*part,length) for part in matches(matrix('q'),ptr,pool,start)])

def teacher():
    if (OUT/'teacher.npz').exists():return
    begin=time.perf_counter()
    z=np.load(OUT/'matches.npz')
    g=np.load(OUT/'layout.npz')['gold'][:N]
    pool=z['pool']
    natural=z['natural']
    y=(g[:,None]==pool).astype('i')
    assert np.all(y.sum(1)==1)
    path=OUT/'teacher_X.npy'
    if not path.exists():
        x=features(np.load(OUT/'post.npy',mmap_mode='r'),z['idx'],z['n'],z['ct'],pool.ravel(),
                   np.log1p(np.diff(matrix('ptr').indptr)))
        np.save(path,x.reshape(N,K,-1))
    x=np.load(path,mmap_mode='r')
    print('teacher inputs',x.shape,flush=True)
    pred=np.full(y.shape,np.nan,'f')
    folds=np.full(N,-1)
    for k,(tr,ev) in enumerate(KFold(4,shuffle=True,random_state=304257).split(g)):
        tr=tr[natural[tr]]
        assert not np.intersect1d(g[tr],g[ev]).size
        model=lgb.LGBMClassifier(n_estimators=115,learning_rate=.075,max_bin=127,num_leaves=27,
                        min_child_samples=100,n_jobs=6,random_state=257,verbose=-1,force_col_wise=True)
        model.fit(x[tr].reshape(-1,x.shape[-1]),y[tr].ravel())
        model.booster_.save_model(str(OUT/f'teacher{k}.txt'))
        pred[ev]=model.booster_.predict(x[ev].reshape(-1,x.shape[-1]),raw_score=True,num_threads=6).reshape(-1,K)
        folds[ev]=k
        print('fold',k,'seconds',round(time.perf_counter()-begin,1),flush=True)
    assert np.isfinite(pred).all() and np.all(folds>=0)
    np.savez(OUT/'teacher.npz',oof=pred,folds=folds,seconds=time.perf_counter()-begin)

def reorder(rank):
    x=score_features(rank[:,:K],N)
    y=np.mean([lgb.Booster(model_file=str(OUT/f'teacher{k}.txt')).predict(
        x,raw_score=True,num_threads=6).reshape(-1,K) for k in range(4)],0)
    order=rank.copy()
    order[:,:K]=np.take_along_axis(rank[:,:K],np.argsort(-y,axis=1,kind='stable'),1)
    return order,y

if __name__=='__main__':
    teacher()

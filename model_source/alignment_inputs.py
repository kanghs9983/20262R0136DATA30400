"""Unsupervised catalog word semantics and product-omitted hard slates.
Input features are constructed without using the identity of a target listing.
"""
import numpy as np,time
from scipy import sparse as sp
from sklearn.utils.extmath import randomized_svd
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from local_postings import OUT as L,N,DEV,matrix
OUT=L.parent/'v408_align'
OUT.mkdir(exist_ok=True)
def prepare():
    path=OUT/'inputs.npz'
    if path.exists():return
    t=time.perf_counter()
    layout=np.load(L/'layout.npz')
    use=layout['meta'][:,0]==0
    df=layout['df'][use]
    idf=np.log(50001./(df+.5)).astype('f')
    title,store,body,rev=[matrix(name)[:,use].tocsr() for name in ('title','store','body','rev')]
    a=title+1.3*store
    print('unigram vocabulary',len(df),flush=True)
    f=OUT/'catalog_svd.npy'
    if not f.exists():
        # Local spectral embedding on immutable descriptions, including rare words.
        h=(2.5*a+body).tocsr()
        h.data=np.log1p(h.data)*np.sqrt(idf[h.indices])
        h=normalize(h)
        u,s,_=randomized_svd(h,n_components=128,n_iter=4,random_state=304408)
        emb=normalize(np.asarray((h.T@u)/np.sqrt(s)))
        np.save(f,emb.astype('f'))
        print('spectral basis',round(time.perf_counter()-t,1),flush=True)
    def pad(m,w):
        m=m.tocsr()
        ids=np.zeros((m.shape[0],w),'i')
        for i in range(len(ids)):
            l,r=m.indptr[i:i+2]
            j=m.indices[l:r]
            if len(j)>w:j=j[np.argsort(-idf[j]*np.sqrt(m.data[l:r]),kind='stable')[:w]]
            ids[i,:len(j)]=j+1
        return ids
    d=pad(a,32)
    q=pad(rev,40).reshape(-1,5,40)
    # Field presence, term statistics and template repetition are document-local.
    m=d>0
    i,j=np.nonzero(m)
    feats=np.zeros((*d.shape,8),'f')
    term=d[i,j]-1
    feats[i,j]=np.stack([idf[term]/6,np.log1p(title[i,term].A1),
        np.log1p(store[i,term].A1),np.log1p(body[i,term].A1),
        *layout['meta'][use][term,1:].T,
        np.log1p(title.getnnz(0)[term])/8.,np.log1p(body.getnnz(0)[term])/8.],1)
    assert len(q)==len(layout['gold'])
    np.savez(path,d=d,q=q,feats=feats,idf=np.r_[0.,idf].astype('f'),seconds=time.perf_counter()-t)
    print('padded',q.shape,d.shape,round(time.perf_counter()-t,1),flush=True)
def negatives():
    path=OUT/'train.npz'
    if path.exists():return
    fold=np.load(L/'crossfit.npz')['fold']
    g=np.load(L/'layout.npz')['gold']
    assert len(np.unique(g))==len(g)
    t=time.perf_counter()
    p=np.zeros((N,300),'i');s=np.zeros((N,300),'f')
    for k in range(4):
        root=L.parent/'v319_cohorts'
        a=np.load(root/f'market{k}.npz');b=np.load(root/f'choice{k}.npz')
        ix=a['take'][DEV:]
        assert np.array_equal(np.flatnonzero(fold==k),ix)
        p[ix]=a['p0'][DEV:];s[ix]=b['s0'][DEV:]
    ok=(p==g[:N,None]).any(1)
    assert np.all(np.diff(np.sort(p,1),axis=1)>0) and np.isfinite(s).all()
    r=(p==g[:N,None]).argmax(1)
    np.savez(path,p=p,s=s,ok=ok,r=r,seconds=time.perf_counter()-t)
    print('training positives recalled',int(ok.sum()),'/',len(ok),flush=True)
if __name__=='__main__':
    with threadpool_limits(4):
        negatives();prepare()

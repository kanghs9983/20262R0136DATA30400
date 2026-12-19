"""v298. Measure task-only memory evidence outside the lexical/embedding bank.
Recreate both frozen heads, checking held original candidates without label-driven mining.
"""
import time
import numpy as np
import torch
import lightgbm as lgb
from sklearn.preprocessing import normalize
from fusion_benchmark import DIR,LOCAL,VEC,FRAG,VIEWS
from local_history import SLOTS,N,H,inputs,reference
from local_postings import matrix
from local_teacher import pool_features
from local_matches import matches
from local_reference_search import attributes,bank,aggregate,amounts
from dual_bank import scored_pairs
from memory_edges import build
from memory_abstain import Edges

WIDTH=32
def prepare(training=False):
    g,m,digest=inputs()
    b=bank()
    df=b[:N*5].getnnz(axis=0)
    idf=np.log((5*N+1)/(df+.5)).astype('f')
    ptr=matrix('ptr')
    post=np.load(LOCAL/'post.npy',mmap_mode='r')
    length=np.log1p(np.diff(ptr.indptr))
    rev=matrix('rev').astype(np.int64)
    mode='fit' if training else 'eval'
    if training:
        fold=np.load(LOCAL/'crossfit.npz')['fold']
        shortlist=np.load(DIR/'panel.npz')['pool'][:N]
        oof=np.load(DIR/'oof_conditional.npz')['score']
        first=np.take_along_axis(shortlist,np.argsort(-oof,1,kind='stable'),1)
        reserve=np.column_stack([np.load(FRAG/'search.npz')['rank'][:N],
            np.load(LOCAL/'mined.npz')['rank'][:N],np.load(VEC/'proposals_fit.npy')])
        inv=np.full(50000,-1,'i')
        inv[g[:N]]=np.arange(N)
    def scaled(x):
        f=x.copy()
        f.data=np.sqrt(f.data*idf[f.indices])
        return normalize(f)
    for n,(v,(l,r)) in enumerate(SLOTS.items()):
        dest=DIR/(f'{v}_train_add.npz' if training else f'{v}_supplement.npz')
        if dest.exists():continue
        t=time.perf_counter()
        a=np.load(VEC/f'bank_{v}_{mode}.npz')
        if training:
            q=a['query']
            cat=np.column_stack([first[q],reserve[q]])
        else:
            cat=np.load(FRAG/'dual.npz')[v]
            q,inv=reference(v,g,False)
        assert np.array_equal(q,a['query'])
        # Independently proposed catalog hits only. There is no row-wise gold lookup.
        covered=np.zeros(50000,bool)
        take=[]
        for orig,choices in zip(a['pool'],cat):
            covered[orig]=True
            available=choices[(inv[choices]>=0)&~covered[choices]]
            if training:available=available[np.sort(np.unique(available,return_index=True)[1])]
            take.append(available[:WIDTH])
            covered[orig]=False
        assert min(map(len,take))==WIDTH
        pool=np.column_stack([a['pool'][:,:2],np.stack(take)])
        ref=inv[pool]
        assert (ref>=0).all()
        x,y=[aggregate(b,slots,df>.06*N*5) for slots in (l,r)]
        xx,yy=amounts(x,idf),amounts(y,idf)
        i=np.repeat(q,pool.shape[1]);j=ref.ravel()
        valid=~(digest[i][:,l,None]==digest[j][:,None,r]).any((1,2)).reshape(pool.shape)
        raw,adj=scored_pairs(i,j,scaled(x),scaled(y),m,l,r)
        ft=attributes(x,y,i,j,idf,xx,yy,m,l,r,raw,adj).reshape(*pool.shape,-1)
        query=sum(rev[h::5] for h in l).tocsr()
        other=np.vstack([pool_features(post,*part,length) for part in matches(query[q],ptr,pool,0)])
        other=other.reshape(*pool.shape,-1)
        groups=fold[q] if training else np.full(len(q),4)
        if training:assert q.max()<N and ref.max()<N
        sim=np.empty(pool.shape,'f')
        product=np.empty(pool.shape,'f')
        for k in np.unique(groups):
            z=np.load(VEC/f'vectors{k}.npz')
            vectors=z['q'].astype('f')
            docs=z['docs'].astype('f')
            rows=np.flatnonzero(groups==k)
            assert np.isin(q[rows],z['ev']).all()
            sim[rows]=np.einsum('ij,ikj->ik',vectors[q[rows],1+2*n],vectors[ref[rows].clip(max=len(vectors)-1),2+2*n])
            product[rows]=np.einsum('ij,ikj->ik',vectors[q[rows],1+2*n],docs[pool[rows]])
            sim[ref>=len(vectors)]=np.nan
        features=np.concatenate([ft,sim[:,:,None],other,product[:,:,None]],2)
        # Original lexical retrieval uses sqrt(tf)*sqrt(idf) instead of sqrt(tf*idf).
        old=np.concatenate([a['x'][:,:2],np.load(VEC/f'catalog_{v}_{mode}.npz')['x'][:,:2]],2)
        assert np.allclose(features[:,:2],old,atol=1.e-5,equal_nan=True)
        np.savez(dest,pool=pool,query=q,x=features,valid=valid,seconds=time.perf_counter()-t)
        print(v,'outside features verified',round(time.perf_counter()-t,1),flush=True)

@torch.inference_mode()
def predict():
    path=DIR/'outside.npz'
    if path.exists():return
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    start=time.perf_counter()
    tree=lgb.Booster(model_file=str(VEC/'grounded.txt'))
    z=np.load(DIR/'normalize.npz')
    net=Edges(len(z['mu'])).cuda().eval()
    net.load_state_dict(torch.load(DIR/'edges.pt',map_location='cuda',weights_only=True))
    def scale(a,mu,sd):
        x=np.nan_to_num(((a.astype('f')-z[mu])/z[sd]).clip(-7,7))
        return torch.as_tensor(x.astype('float16'),device='cuda').float()
    output={}
    for v in VIEWS:
        a=np.load(DIR/f'{v}_supplement.npz')
        x=a['x']
        raw=tree.predict(x.reshape(-1,x.shape[-1]),raw_score=True,num_threads=5).reshape(x.shape[:2])
        edges=np.load(DIR/f'{v}_supplement_edges.npz')['x']
        assert np.allclose(edges[:,:2],np.load(DIR/f'{v}_eval_edges.npz')['x'][:,:2],atol=.003)
        first=scale(x,'mu','sd');second=scale(edges,'me','se')
        ns=torch.cat([net(i,j)-net.none for i,j in zip(first.split(128),second.split(128))]).cpu().numpy()
        for kind,score,src in [('tree',raw,VEC/'grounded.npz'),('edge',ns,DIR/'neural_bank.npz')]:
            old=np.load(src)
            pool=np.column_stack([old[v],a['pool'][:,2:]])
            scores=np.column_stack([old[v+'_score'],np.where(a['valid'][:,2:],score[:,2:],-np.inf)])
            order=np.argsort(-scores,axis=1,kind='stable')[:,:64]
            key=v+'_'+kind
            output[key]=np.take_along_axis(pool,order,1)
            output[key+'_score']=np.take_along_axis(scores,order,1)
            assert (np.diff(np.sort(output[key],1),axis=1)>0).all()
    np.savez(path,seconds=time.perf_counter()-start,**output)

if __name__=='__main__':
    prepare()
    build(extra=True)
    predict()

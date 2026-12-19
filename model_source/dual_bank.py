"""v274. Direct disjoint reference retrieval with lexical/time and task-only neural proposals."""
import time
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import normalize
from local_reference_search import DEST as OLD,attributes,bank,aggregate,amounts,inputs,SLOTS,N,H
from paired_vectors import DEST,OUT

def scored_pairs(i,j,x,y,m,left,right):
    a=m[i][:,left,0]
    b=m[j][:,right,0]
    delta=np.abs(a[:,:,None]-b[:,None,:]).min(2)
    width=np.ptp(b,axis=1)
    raw=np.concatenate([x[i[k:k+2048]].multiply(y[j[k:k+2048]]).sum(1).A1
                        for k in range(0,len(i),2048)])
    cost=np.log1p(delta/(90+.5*width[:,None])).sum(1)
    return raw,raw-.015*cost-.004*np.log1p(width/180.)

def prepare():
    g,m,digest=inputs()
    b=bank()
    df=b[:N*5].getnnz(axis=0)
    idf=np.log((5*N+1)/(df+.5)).astype('f')
    def scaled(x):
        f=x.copy()
        f.data=np.sqrt(f.data*idf[f.indices])
        return normalize(f)
    fold=np.load(OUT/'crossfit.npz')['fold']
    for n,(v,(l,r)) in enumerate(SLOTS.items()):
        x,y=[aggregate(b,slots,df>.06*N*5) for slots in (l,r)]
        xx,yy=amounts(x,idf),amounts(y,idf)
        sx,sy=scaled(x),scaled(y)
        for name in ('fit','eval'):
            path=DEST/f'bank_{v}_{name}.npz'
            if path.exists():continue
            t=time.perf_counter()
            old=np.load(OLD/f'{v}_{name}.npz')
            z=np.load(DEST/f'signals_{name}.npz')
            q=old['query']
            ref=z[v+'_proposal'][:,:32]
            pool=g[ref]
            dup=(pool[:,:,None]==old['pool'][:,None,:]).any(2)
            i=np.repeat(q,ref.shape[1]);j=ref.ravel()
            ok=~(digest[i][:,l,None]==digest[j][:,None,r]).any((1,2))
            if name=='fit':assert i.max()<N and j.max()<N
            raw,adj=scored_pairs(i,j,sx,sy,m,l,r)
            extra=attributes(x,y,i,j,idf,xx,yy,m,l,r,raw,adj).reshape(*pool.shape,-1)
            sim=np.zeros_like(ref,'f')
            groups=fold[q] if name=='fit' else np.full(len(q),4)
            for k in np.unique(groups):
                vectors=np.load(DEST/f'vectors{k}.npz')['q'].astype('f')
                for rows in np.array_split(np.flatnonzero(groups==k),16):
                    sim[rows]=np.einsum('ij,ikj->ik',vectors[q[rows],1+2*n],vectors[ref[rows],2+2*n])
            signals=np.column_stack([z[v+'_sim'],sim])
            features=np.concatenate([old['x'],extra],1)
            feat=np.concatenate([features,signals[:,:,None]],2)
            valid=np.column_stack([old['valid'],ok.reshape(pool.shape)&~dup])
            np.savez(path,x=feat,pool=np.column_stack([old['pool'],pool]),valid=valid,query=q,seconds=time.perf_counter()-t)
            print(name,v,round(time.perf_counter()-t,1),int((~ok).sum()),flush=True)

def run():
    path=DEST/'newbank.npz'
    if path.exists():return
    prepare()
    g=np.load(OUT/'layout.npz')['gold'][:N]
    t=time.perf_counter()
    xs=[];ys=[]
    for v in SLOTS:
        z=np.load(DEST/f'bank_{v}_fit.npz')
        assert np.isin(z['pool'],g).all()
        mask=z['valid']
        xs.append(z['x'][mask]);ys.append((z['pool']==g[z['query'],None])[mask])
    model=lgb.LGBMClassifier(n_estimators=155,max_bin=127,learning_rate=.07,num_leaves=27,
           min_child_samples=85,reg_lambda=5,n_jobs=6,random_state=304268,force_col_wise=True,verbosity=-1)
    model.fit(np.vstack(xs),np.concatenate(ys))
    model.booster_.save_model(str(DEST/'newbank.txt'))
    fit=time.perf_counter()-t
    t=time.perf_counter()
    data={}
    for v in SLOTS:
        z=np.load(DEST/f'bank_{v}_eval.npz')
        a=z['x']
        score=model.booster_.predict(a.reshape(-1,a.shape[2]),raw_score=True,num_threads=6).reshape(a.shape[:2])
        score[~z['valid']]=-np.inf
        for width,suffix in [(64,'_old'),(96,'')]:
            order=np.argsort(-score[:,:width],axis=1,kind='stable')[:,:64]
            data[v+suffix]=np.take_along_axis(z['pool'],order,1)
            data[v+suffix+'_score']=np.take_along_axis(score,order,1)
            assert np.isfinite(data[v+suffix+'_score']).all()
    np.savez(path,train=fit,seconds=time.perf_counter()-t,**data)
    print('bank done',round(fit,2),flush=True)

if __name__=='__main__':run()

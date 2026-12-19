"""v301-v302: match the tree's training negatives to the expanded reference task.
Fit on the training side of the original split. Freeze v300's cold decisions.
"""
import time
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from fusion_benchmark import DIR,LOCAL,ROOT,VIEWS,FRAG,baseline,log,ranks,prior
from audit_abstention import route
from paired_market import market
from local_postings import N,DEV

OUT=DIR/'matched'
CMD='python expanded_witness.py'

def frozen(a):
    f=DIR/'v300_freeze.npz'
    if not f.exists():
        from audit_matched_bank import evaluate
        m=evaluate()
        np.savez(f,qids=a['qids'],gold=a['gold'],**m)
    m=np.load(f)
    assert all(np.array_equal(m[k],a[k]) for k in ['qids','gold'])
    assert [int((ranks(m[v],a['gold'])<=10).sum()) for v in VIEWS]==[3393,3361]
    return m

def compare(a,old,preds):
    from audit_local_index import difference
    s=np.load(ROOT/'v235_cold_expansion/conditional.npz')
    assert np.array_equal(s['qids'],a['qids'])
    info={}
    for v in VIEWS:
        n,r,b=[ranks(z[v],a['gold']) for z in (preds,old,a)]
        def nets(ref):
            d=(n<=10).astype(int)-(ref<=10)
            return np.bincount(s['fold'],weights=d).astype(int).tolist()
        info[v]=dict(v300=difference(n,r),fold_vs_v300=nets(r),fold_vs_v278=nets(b))
        print(v,'vs v300',info[v]['v300'],'vs v278 folds',nets(b),flush=True)
    return info

def sample(v,mode):
    from memory_abstain import examples
    x,valid,e,p,q=examples(v,mode,True)
    del e
    # Dense and lexical nominations overlap. Only active members must be unique.
    active=np.where(valid,p,50000+np.arange(p.shape[1]))
    assert (np.diff(np.sort(active,1),axis=1)>0).all()
    assert (valid.sum(1)>=64).all() and not np.isinf(x).any()
    # The single reference omitted from v271 vector training has no cosine.
    i,j,h=np.where(np.isnan(x)&valid[:,:,None])
    if len(i):
        assert mode=='eval' and (h==56).all()
        assert not np.isin(p[i,j],np.load(LOCAL/'layout.npz')['gold']).any()
    return x,valid,p,q

def train():
    dst=OUT/'tree.npz'
    if dst.exists():return
    g=np.load(LOCAL/'layout.npz')['gold']
    assert len(g)==len(np.unique(g))==N+DEV+4000
    path=OUT/'tree.txt'
    if not path.exists():
        fit(g,path)
    tree=lgb.Booster(model_file=str(path))
    assert tree.num_trees()==155
    now=time.perf_counter()
    res={}
    for v in VIEWS:
        x,ok,p,q=sample(v,'eval')
        assert np.array_equal(q,np.arange(N+DEV,len(g)))
        raw=tree.predict(x.reshape(-1,x.shape[2]),raw_score=True,num_threads=6).reshape(p.shape)
        raw[~ok]=-np.inf
        order=np.argsort(-raw,1,kind='stable')[:,:64]
        res[v]=np.take_along_axis(p,order,1)
        res[v+'_score']=np.take_along_axis(raw,order,1)
        assert np.isfinite(res[v+'_score']).all()
        del x
    np.savez(dst,**res,seconds=time.perf_counter()-now)

def fit(g,path):
    t=time.perf_counter()
    xs=[];ys=[];ix=[]
    for v in VIEWS:
        x,valid,p,q=sample(v,'fit')
        assert np.isin(p,g[:N]).all() and q.max()<N
        xs.append(x[valid])
        ys.append((p==g[q,None])[valid])
        ix.extend(q)
        del x
    assert np.array_equal(np.sort(ix),np.arange(N))
    print('fit rows and positives',sum(map(len,ys)),sum(y.sum() for y in ys),flush=True)
    model=lgb.LGBMClassifier(n_estimators=155,max_bin=127,learning_rate=.07,num_leaves=27,
        min_child_samples=85,reg_lambda=5,n_jobs=6,random_state=304268,force_col_wise=True,verbosity=-1)
    model.fit(np.vstack(xs),np.concatenate(ys))
    model.booster_.save_model(str(path))
    (OUT/'fit_seconds.txt').write_text(str(time.perf_counter()-t))

def evaluate():
    a=baseline()
    m=frozen(a)
    tree=np.load(OUT/'tree.npz')
    nn=np.load(OUT/'neural_bank.npz')
    outside=np.load(DIR/'outside.npz')
    info={}
    for v in VIEWS:
        now,old,net,champ=[ranks(p,a['gold'])<=10 for p in (tree[v],outside[v+'_tree'],nn[v],m[v])]
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        assert known[tree[v]].all()
        info[v]=dict(hits=int(now.sum()),new_vs_tree=int((now&~old).sum()),lost_vs_tree=int((old&~now).sum()),
                     extra_vs_v300=int((now&~champ).sum()),unique_vs_both=int((now&~net&~champ).sum()))
    print(info)
    timing=dict(seconds=float(tree['seconds']))
    if (OUT/'fit_seconds.txt').exists():
        timing['train']=float((OUT/'fit_seconds.txt').read_text())
    log('v301_bank',tree,CMD,'reference only, expanded training negatives in tree, fixed v298 eval pool',
        timing,info)
    t=time.perf_counter()
    cat=np.load(FRAG/'dual.npz')
    pred={}
    for v in VIEWS:
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        assert (k[a[v]]==k[m[v]]).all()
        args=(a[v],k,prior(v,a['qids']),cat[v],cat[v+'_score'])
        admit,_=route(*args,tree,nn,v,admit_only=True)
        fallback=market(*args,tree[v],tree[v+'_score'],True)
        warm=np.where((admit==a[v]).all(1)[:,None],fallback,admit)
        assert (k[warm[warm!=a[v]]]).all() and (k[warm]==k[a[v]]).all()
        pred[v]=np.where(k[a[v]],warm,m[v])
    np.savez(OUT/'v302.npz',**pred)
    log('v302_matched',pred,CMD,'v300 policy with matched tree and neural hard negatives',
        dict(seconds=time.perf_counter()-t,scope='warm decisions'),compare(a,m,pred))

if __name__=='__main__':
    with threadpool_limits(3):
        train()
        evaluate()

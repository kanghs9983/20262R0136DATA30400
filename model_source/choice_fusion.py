"""Learn cross-channel utility on development only. No archived model inputs."""
import time
import numpy as np
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from exchange_benchmark import OUT,DIR,VIEWS,N,DEV,LOCAL,log,ranks
from fusion_benchmark import FRAG

CMD='python exchange_development.py && python choice_fusion.py'
def lookup(p,rank,score,fill=np.nan):
    """Gather catalog scores. A padded -1 is missing on either side."""
    if rank.shape!=score.shape or len(rank)!=len(p):
        raise ValueError('Mismatched score or query dimensions')
    if any(a.size and (a.min() < -1 or a.max() >= 50000) for a in (p,rank)):
        raise ValueError('Unexpected catalog index')
    out=np.empty(p.shape,dtype='d')
    # Reserve a private column for padding so -1 never aliases a live item.
    tmp=np.full((48,50001),fill,dtype='d')
    for i in range(0,len(p),48):
        s=slice(i,i+48)
        k=np.arange(len(p[s]))[:,None]
        tmp[k,rank[s]]=score[s]
        tmp[:len(p[s]),-1]=fill
        out[s]=tmp[k,p[s]]
        tmp[k,rank[s]]=fill
    return out

def sources(dev,v):
    if dev:
        src=dict(np.load(OUT/f'dev_{v}.npz'))
        assert np.array_equal(src['rows'],np.arange(N,N+DEV))
    else:
        a=np.load(FRAG/'dual.npz')
        tree=np.load(DIR/'outside.npz')
        net=np.load(DIR/'matched/neural_bank.npz')
        src={'known':np.load(LOCAL/'witness.npz')[v+'_reference']}
        for b in ('','_score'):
            src['cat'+b]=a[v+b]
            src['tree'+b]=tree[v+'_tree'+b]
            src['neural'+b]=net[v+b]
    sl=slice(0,DEV) if dev else slice(DEV,None)
    p=np.load(DIR/'depth/late.npz')['pool'][sl]
    s=np.load(DIR/'depth/conditional.npz')['score'][sl]
    order=np.argsort(-s,axis=1,kind='stable')
    src['wide']=np.take_along_axis(p,order,1)
    src['wide_score']=np.take_along_axis(s,order,1)
    for name in ['tree','neural']:
        assert src['known'][src[name]].all()
    return src

def merge(src):
    nominees=np.column_stack([src['cat'][:,:196],src['neural'][:,:32],src['tree'][:,:32],
                              src['wide'][:,:40],src['cat'][:,196:]])
    p=np.stack([row[np.sort(np.unique(row,return_index=True)[1])[:300]] for row in nominees])
    assert (np.diff(np.sort(p,axis=1),axis=1)>0).all()
    return p

def design(src,p):
    k=src['known'][p]
    feats=[k.astype('f')]
    for key in ('cat','wide','tree','neural'):
        rank=src[key]
        score=src[key+'_score']
        val=lookup(p,rank,score)
        available=np.isfinite(val)
        active=k if key in ('tree','neural') else np.ones_like(k)
        # A missing score contributes no positive evidence beyond the channel's
        # actual censoring point. Reference scores are undefined on cold products.
        floor=score[:,-1:]
        x=np.where(available,val,floor)
        for part in [active] if key in ('tree','neural') else [k,~k]:
            feats.extend([part*np.clip(x+5,-6,9),part*available,
                          part*np.maximum(0,x+2),part*np.maximum(0,-5-x)])
    return np.stack(feats,axis=2).astype('f')

def prepare(dev,v):
    path=OUT/('panel_'+('dev_' if dev else 'held_')+v+'.npz')
    if not path.exists():
        t=time.perf_counter()
        data=sources(dev,v)
        p=merge(data)
        x=design(data,p)
        assert np.isfinite(x).all()
        np.savez(path,pool=p,x=x,cat=data['cat'][:,:10],bank=data['neural'][:,:10],
                 seconds=time.perf_counter()-t)
    return dict(np.load(path))

def train(x,match,which):
    fit=which[match[which].any(1)]
    a=x[fit].astype('d')
    m=match[fit]
    # Natural positive vs every rival on exactly this slate.
    def objective(beta):
        s=a@beta
        return (logsumexp(s,axis=1).sum()-s[m].sum()+4*beta@beta,
                np.einsum('ij,ijk->k',softmax(s,axis=1)-m,a)+8*beta)
    sol=minimize(objective,np.zeros(a.shape[2]),jac=True,method='L-BFGS-B')
    assert sol.success
    return sol.x

def assessment(r,b):
    n=r<=10;o=b<=10
    return dict(hits=int(n.sum()),new=int((n&~o).sum()),lost=int((o&~n).sum()),
                oracle=int((r<=300).sum()))

def run():
    data=[prepare(True,v) for v in VIEWS]
    t=time.perf_counter()
    x=np.vstack([d['x'] for d in data])
    p=np.vstack([d['pool'] for d in data])
    g=np.load(LOCAL/'layout.npz')['gold']
    assert len(np.unique(g))==len(g)
    target=np.tile(g[N:N+DEV],2)
    y=p==target[:,None]
    # Group both renderings of the same product. Match v308's omitted folds.
    fold=np.tile(np.load(DIR/'depth/conditional.npz')['development_fold'],2)
    s=np.empty(p.shape,'f')
    params=[]
    for j in range(5):
        tr=np.flatnonzero(fold!=j)
        ev=np.flatnonzero(fold==j)
        assert not np.intersect1d(target[tr],target[ev]).size
        w=train(x,y,tr)
        params.append(w)
        s[ev]=x[ev]@w
    w=train(x,y,np.arange(len(x)))
    fit=time.perf_counter()-t
    ranked=np.take_along_axis(p,np.argsort(-s,axis=1,kind='stable'),1)
    res={};info={};sec=0.
    for i,v in enumerate(VIEWS):
        sub=slice(DEV*i,DEV*(i+1))
        info[v]={'dev_grouped':assessment(ranks(ranked[sub],target[sub]),ranks(data[i]['cat'],target[sub]))}
        print(v,info[v],flush=True)
        d=prepare(False,v)
        start=time.perf_counter()
        preds=d['x']@w
        res[v]=np.take_along_axis(d['pool'],np.argsort(-preds,axis=1,kind='stable'),1)
        sec+=time.perf_counter()-start
        np.savez(OUT/f'utility_{v}.npz',dev=s[sub],held=preds)
        info[v]['historical']=assessment(ranks(res[v],g[N+DEV:]),ranks(d['cat'],g[N+DEV:]))
        info[v]['assembly']=float(d['seconds'])
        print(v,info[v]['historical'],flush=True)
    np.savez(OUT/'weights.npz',beta=w,fold_weights=np.stack(params),fold=fold)
    log('v310_choice',res,CMD,'task-only 300-way conditional choice on 800 development products',
        dict(train=fit,seconds=sec,scope='fusion only including development cross-check'),info,True)

if __name__=='__main__':
    with threadpool_limits(3):run()

"""Conditional reference verification on textually similar listings.
Use a three-way product split. One block learns expected review embeddings
given catalog E5 vectors. Two other blocks supply positive and hard negative
pairs. A fourth candidate block is excluded from both fits. Only local inputs.
"""
import time,json
from pathlib import Path
import numpy as np
from scipy.linalg import solve
import lightgbm as lgb
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from local_history import inputs,SLOTS
from v522_benchmark import OUT,ROOT,N,DEV,VIEWS,LOCAL
from large_geometry import original,route
T=ROOT/'v558_identity'
T.mkdir(exist_ok=True)
H=N+DEV

def save(file,**data):
    tmp=file.with_suffix('.part.npz')
    np.savez(tmp,**data)
    tmp.replace(file)

def source():
    f=T/'metadata.npz'
    if not f.exists():
        g,m,h=inputs()
        save(f,g=g,m=m,h=h)
    z=np.load(f)
    g=z['g']
    assert np.array_equal(g[:-1],np.load(LOCAL/'layout.npz')['gold'])
    src=json.loads((ROOT/'v475_latent/sources.json').read_bytes())
    check=json.loads((ROOT/'v469_e5/checked_v1.json').read_bytes())
    assert src['name']==check['small']=='intfloat/e5-small'
    assert src['weights']==check['verified_small'] and src['revision']==check['small_revision']
    # Same v475 states as verified by reference_geometry.data. One legacy
    # reference not present here is left unscored, never filled from another.
    states=np.load(ROOT/'v475_latent/states.npy')
    assert states.shape==(len(g)-1,5,384)
    a,b=route()
    assert np.array_equal(a,g[:N])
    r=states.astype('f')
    _,d=original()
    return g[:-1],z['m'][:-1],z['h'][:-1],r,normalize(d-d.mean(0)),b

def index(view,r,m,h):
    left,right=SLOTS[view]
    assert not set(left)&set(right)
    def side(slots):
        y=r[:,slots]
        return y,y.mean(1),m[:,slots],h[:,slots]
    return side(left),side(right)

def stats(z):
    return [z.min(1),z.mean(1),z.max(1)]

def signals(arr,i,j,mu,center):
    # No use of the query item's catalog representation. Both sets are
    # matched against the candidate's expected review language only.
    a,b=arr
    left,x,u,d=[z[i] for z in a];right,y,v,h=[z[j] for z in b]
    valid=~(d[:,:,None]==h[:,None,:]).any((1,2))
    x-=center;y-=center;left-=center;right-=center
    z=mu[j]-center
    def cosine(x,y):
        return (x*y).sum(-1)/np.sqrt(np.maximum(1e-12,(x*x).sum(-1)*(y*y).sum(-1)))
    # Baseline verifier only sees review geometry and marked times.
    sim=cosine(left[:,:,None,:],right[:,None,:,:])
    f=[cosine(x,y),*stats(sim.reshape(len(i),-1)),sim.max(1).min(1),sim.max(2).min(1),
       cosine(left[:,0],left[:,1]),cosine(right[:,0],right[:,1]),cosine(right[:,1],right[:,2]),
       cosine(right[:,0],right[:,2])]
    dt=np.abs(u[:,:,None,0]-v[:,None,:,0])
    f.extend(stats(np.log1p(dt.reshape(len(i),-1))))
    f.extend([np.log1p(dt.min(2).max(1)),np.log1p(dt.min(1).max(1))])
    for c in range(1,4):
        s=u[:,:,c];t=v[:,:,c]
        f.extend([np.abs(s.mean(1)-t.mean(1)),s.std(1),t.std(1)])
    control=len(f)
    # Residual agreement compared with an unrelated pair drawn from
    # the same kind of product. Low-quality references can contradict a match.
    q=x-z;w=y-z
    aa=left-z[:,None];bb=right-z[:,None]
    joint=cosine(aa[:,:,None],bb[:,None])
    f.extend([cosine(x,z),cosine(y,z),cosine(q,w),cosine(q,y),cosine(x,w),
              (q*w).sum(1),(z*z).sum(1),(q*q).sum(1),(w*w).sum(1),
              *stats(cosine(left,z[:,None])),*stats(cosine(right,z[:,None])),
              *stats(joint.reshape(len(i),-1)),joint.max(1).min(1),joint.max(2).min(1)])
    return np.column_stack(f).astype('f'),valid,control

def pairs(arr,i,j,mu,center):
    xs=[];ok=[]
    for a in range(0,len(i),512):
        t=slice(a,a+512)
        x,o,c=signals(arr,i[t],j[t],mu,center)
        xs.append(x);ok.append(o)
    return np.vstack(xs),np.concatenate(ok),c

def hard(y):
    # One representative from each depth, with no query or outcome in the search.
    out=[]
    for start in range(0,len(y),128):
        s=y[start:start+128]@y.T
        s[s>.98]=-np.inf
        u=np.argpartition(-s,127,axis=1)[:,:128]
        v=np.argsort(-np.take_along_axis(s,u,1),axis=1)
        out.append(np.take_along_axis(u,v[:,[0,1,3,7,15,31,63,127]],1))
    return np.vstack(out)

def learn(j,g,r,d,block,arr):
    f=T/f'fit{j}.npz'
    if f.exists():return dict(np.load(f))
    t=time.perf_counter()
    which=block[g[:N]]
    tr=np.flatnonzero(which==(j+1)%4)
    match=np.flatnonzero((which!=j)&(which!=(j+1)%4))
    assert not np.intersect1d(tr,match).size and not np.isin(j,block[g[np.r_[tr,match]]])
    # Centering excludes all products outside the predictor's fit group.
    base=r[tr].mean((0,1))
    y=r[tr].mean(1)-base
    a=d[g[tr]]
    mat=solve(a.T@a+np.eye(a.shape[1],dtype='f')*(len(a)/a.shape[1]),a.T@y,assume_a='pos')
    mu=d[g]@mat+base
    neg=match[hard(d[g[match]])]
    assert (match[:,None]!=neg).all()
    candidates=np.column_stack([match,neg])
    rows=np.arange(len(match))%2
    xs=[];ys=[]
    for l,view in enumerate(VIEWS):
        z=rows==l
        ii=np.repeat(match[z],9)
        jj=candidates[z].ravel()
        x,ok,c=pairs(arr[view],ii,jj,mu,base)
        # Remove all examples for a training row with a cross-slot duplicate.
        ok&=np.repeat(ok.reshape(-1,9)[:,0],9)
        xs.append(x[ok]);ys.append((ii[ok]==jj[ok]).astype('i'))
    x=np.vstack(xs);y=np.concatenate(ys)
    for key,n in [('raw',c),('aware',x.shape[1])]:
        model=lgb.train(dict(objective='binary',num_threads=3,verbosity=-1,num_leaves=15,min_data_in_leaf=80,
            learning_rate=.065,lambda_l2=4.,seed=304558,force_col_wise=True),lgb.Dataset(x[:,:n],label=y),num_boost_round=90)
        model.save_model(str(T/f'{key}{j}.txt'))
    save(f,coef=mat,base=base,seconds=time.perf_counter()-t,control=c,positives=y.sum(),total=len(y))
    print('omitted block',j,'training positives',int(y.sum()),'pairs',len(y),flush=True)
    return dict(np.load(f))

def compute(dev,g,arr,d,blocks,fits):
    name='dev' if dev else 'held'
    for view in VIEWS:
        dst=T/f'{name}_{view}.npz'
        if dst.exists():continue
        start=time.perf_counter()
        p=np.load(ROOT/f'v310_exchange/panel_{name}_{view}.npz')['pool']
        k=np.load(ROOT/f'v310_exchange/dev_{view}.npz')['known'] if dev else np.load(LOCAL/'witness.npz')[view+'_reference']
        lookup=np.full(50000,-1,'i')
        lookup[g]=np.arange(len(g))
        lookup[~k]=-1
        bank=lookup[p]
        row,col=np.where(bank>=0)
        ref=bank[row,col]
        req=row+(N if dev else H)
        assert (ref<(H if dev else len(g))).all()
        logits=np.full((*p.shape,2),np.nan,dtype='f')
        for j,z in enumerate(fits):
            r=np.flatnonzero(blocks[g[ref]]==j)
            if not len(r):continue
            mu=d[g]@z['coef']+z['base']
            x,ok,c=pairs(arr[view],req[r],ref[r],mu,z['base'])
            assert c==int(z['control'])
            for l,(key,n) in enumerate([('raw',c),('aware',x.shape[1])]):
                clf=lgb.Booster(model_file=str(T/f'{key}{j}.txt'))
                logits[row[r[ok]],col[r[ok]],l]=clf.predict(x[ok,:n],raw_score=True,num_threads=3)
        valid=np.isfinite(logits[:,:,0])
        assert (valid<=k[p]).all() and np.array_equal(valid,np.isfinite(logits[:,:,1]))
        save(dst,p=p,logits=logits,seconds=time.perf_counter()-start)
        print(name,view,'direct pairs',int(valid.sum()),'missing',int(k[p].sum()-valid.sum()),flush=True)

def run(dev=True):
    g,m,h,r,d,block=source()
    arr={v:index(v,r,m,h) for v in VIEWS}
    fits=[learn(i,g,r,d,block,arr) for i in range(4)]
    compute(dev,g,arr,d,block,fits)
if __name__=='__main__':
    with threadpool_limits(3):run()

"""Role blind nominations. Preserve original 300, add up to 300 competitors
from the full 50k. Store absolute physical features on the local SSD only."""
import time,sys
import numpy as np
from scipy.special import logsumexp
from universe_cache import C,D,files,check,manifest,G,BLOCK,GALLERY,groups,design,sha,save,commit,threadpool_limits
from universe_event_rank import OUTPUT,dest,dep
from basket_buyer import MODEL,ROOT as B
from strong_bank import L,R,OLD
from arena_input import matrix,posting,verified
from arena_teacher import assemble

ROOT=C/'frontier'
F=D/'frontier'
for path in [ROOT,F]:path.mkdir(exist_ok=True)
INDEX=F/'market.npz'
SIZE=300
WIDTH=SIZE+300
def part(i):return ROOT/f'batch_{i}.npz'
def source():
    return [sha(k) for k in [GALLERY/'gallery.npz',manifest('train'),OUTPUT,MODEL,
        OLD/'clock.npz',L/'ptr.npz',L/'post.npy',R/'v332_family/local.npz']]

def table():
    q=groups()['train']
    a=np.load(OUTPUT)
    assert np.array_equal(a['q'],q) and a['proof'].tolist()==dep()
    gallery=np.load(GALLERY/'gallery.npz')
    p=gallery['p'][q].astype('i')
    out=a['items'][-1].astype('i')
    assert p.shape==out.shape==(len(q),300)
    # Do not synthesize any further rows. Duplicates are structural and
    # excluded from both loss and rank; every first nomination is valid.
    products=np.c_[p,out]
    ok=np.ones_like(products,dtype=bool)
    for j in range(0,len(q),128):
        sl=slice(j,j+128)
        ok[sl,300:]=~(out[sl,:,None]==p[sl,None,:]).any(2)
    assert int(ok.sum())==len(np.unique((np.arange(len(q))[:,None]*G+products).ravel()))
    return a,q,products,ok

def channels(q):
    rev=matrix('rev')[:5*len(design()[0])].astype(np.int64)
    qs=sum(rev[j::5]*(1<<j) for j in range(5)).tocsr()
    ptr=matrix('ptr')
    ptr.data=(ptr.data//8)*32+1
    post=np.load(L/'post.npy',mmap_mode='r')
    lengths=np.log1p(np.diff(ptr.indptr))
    prior=np.load(R/'v332_family/local.npz')
    rv=prior['vec'][q].astype('f')
    title=prior['title'].astype('f');body=prior['body'].astype('f')
    clock=dict(np.load(OLD/'clock.npz'))
    def material(ix,pp,raw,dyn,u):
        # Every product gets the same channels, independently of source.
        x,r=posting(qs[q[ix]],ptr,post,lengths,pp,0)
        def sim(t):
            return np.concatenate([t[pp[h:h+8]]@rv[ix[h:h+8]].transpose(0,2,1) for h in range(0,len(ix),8)])
        r=np.concatenate([r,sim(title)[...,None],sim(body)[...,None]],3)
        # A fresh calibration uses common raw evidence, never the N-way
        # means/variances calculated on an arbitrarily padded source.
        fine=assemble(q[ix],pp,raw[:,:,:3],x.astype('f2'),r.astype('f2'),clock)[:,:,:-24]
        features=np.concatenate([fine,raw[:,:,3:6],dyn,u[:,:,:].mean(2,keepdims=True),
            np.sort(u,axis=2),np.sort(raw[:,:,6:].reshape(len(ix),WIDTH,5,4),axis=2).reshape(len(ix),WIDTH,-1)],2)
        feature=features.astype('f2')
        assert np.isfinite(feature).all()
        return feature
    return material

def build(verify):
    tic=time.perf_counter()
    if INDEX.exists():
        z=np.load(INDEX)
        assert z['source'].tolist()==source()
        for i,key in enumerate(z['hashes']):assert sha(part(i))==key
        print('verified',len(z['q']),int(z['ok'].sum()))
        if not verify:return
    verified()
    a,q,p,ok=table()
    info=check('train')
    print('nominees',len(q),int(ok.sum()),'valid extra',np.percentile(ok[:,300:].sum(1),[10,50,90]),flush=True)
    proof=source()
    material=channels(q)
    sig=[];risk=[];ages=[]
    for j,f in enumerate(files('train')):
        ix=np.arange(j*BLOCK,min(len(q),(j+1)*BLOCK))
        d=part(j)
        if (not d.exists() or verify and j in (0,40,120,159)):
            assert sha(f)==info['sha'][j] and sha(dest(j))==a['hashes'][j]
            y=np.load(B/f'single_{j}.npz')
            assert y['model']==sha(MODEL) and y['cache']==info['sha'][j]
            pp=p[ix]
            rid=np.arange(len(ix))[:,None]
            raw=np.load(f,mmap_mode='r')[rid,pp].astype('f')
            mass=np.load(dest(j),mmap_mode='r')
            dyn=mass[:,rid,pp].transpose(1,2,0)
            u=y['x'].transpose(0,2,1)[rid,pp].astype('f')
            feature=material(ix,pp,raw,dyn,u)
            t=mass[-1].copy()
            t[rid,pp]=-np.inf
            outside=logsumexp(t,axis=1)
            assert np.max(abs(np.logaddexp(logsumexp(np.where(ok[ix],dyn[:,:,-1],-np.inf),1),outside)))<1.e-4
            values=dict(feature=feature,prior=dyn[:,:,-1],remain=outside,q=q[ix],p=pp,source=proof)
            if d.exists():
                old=np.load(d)
                for k,v in values.items():np.testing.assert_array_equal(v,old[k])
            else:
                assert not verify
                save(d,**values)
        z=np.load(d)
        assert z['source'].tolist()==proof and np.array_equal(z['p'],p[ix]) and np.array_equal(z['q'],q[ix])
        risk.append(z['prior']);ages.append(z['remain'])
        sig.append(sha(d))
        if j%20==0:print('detailed',j,z['feature'].shape,round(time.perf_counter()-tic,1),flush=True)
    values=dict(p=p,q=q,ok=ok,prior=np.vstack(risk),remain=np.concatenate(ages),source=proof,hashes=sig)
    if INDEX.exists():
        old=np.load(INDEX)
        for k,v in values.items():np.testing.assert_array_equal(v,old[k])
    else:
        assert not verify
        save(INDEX,**values,seconds=time.perf_counter()-tic,commit=commit())
    print('market complete',flush=True)

if __name__=='__main__':
    with threadpool_limits(3):build('--verify' in sys.argv)

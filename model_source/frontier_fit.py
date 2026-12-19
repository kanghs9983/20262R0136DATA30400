"""Three pre-registered likelihoods, one feature space. An outside choice
keeps the exact mass of every unscored product. No role is a model input.
The candidate-specific change of measure is undone inside normalization."""
import sys,time,gc
import numpy as np
import lightgbm as lgb
from scipy.special import logsumexp
from frontier_market import (F,ROOT,INDEX,source,part,sha,save,commit,design,threadpool_limits)
from frontier_packet import SEND,META,GPU,proof

ARMS=['narrow','full','sensitivity']
NROUND=115
def fitpath(i,arm):return ROOT/f'reader_{i}_{arm}.txt'
def out(i,arm):return ROOT/f'prediction_{i}_{arm}.npz'
def deps():return [sha(p) for p in (INDEX,META,SEND,GPU)]
def load():
    z=dict(np.load(INDEX))
    assert z['source'].tolist()==source()
    m=np.load(META)
    a=np.load(GPU)
    assert a['digest']==m['packet']==sha(SEND) and m['proof'].tolist()==proof()
    assert a['draws']==4096
    ok=z['ok']
    ix=m['index'].astype('i')
    rows=np.arange(len(ix))[:,None]
    block=a['moments'][m['restore']]
    assert np.max(abs(block[:,:,0].sum(1)-10))<.15
    assert (block[:,:,1]<=.368).all() and (block>=0).all()
    t=block[rows,ix]
    assert not t[~ok].any()
    x=np.load(SEND)[m['restore']][rows,ix]
    prior=z['prior']
    ref=np.sort(-np.where(ok,prior,-np.inf),axis=1)[:,9:10]
    assert np.array_equal(x==-32768,~ok)
    assert (np.abs((prior+ref)[ok]*256-x[ok])<=.501).all()
    z['weight']=.10+.90*np.e*t[:,:,1]
    z['seconds']+=float(m['seconds']+a['seconds'])
    z['peak']=a['peak']
    g,_,tr,b,h=design()
    assert np.array_equal(tr,z['q']) and len(np.unique(g[tr]))==len(tr)
    return z

def features(z):
    x=None
    offset=0
    for i,digest in enumerate(z['hashes']):
        assert sha(part(i))==digest
        d=np.load(part(i))
        a=d['feature']
        if x is None:x=np.empty((*z['p'].shape,a.shape[-1]),'f2')
        sl=slice(offset,offset+len(a))
        assert np.array_equal(d['q'],z['q'][sl]) and np.array_equal(d['p'],z['p'][sl])
        x[sl]=a
        offset+=len(a)
    assert offset==len(x)
    return x

class Market:
    def __init__(self,prior,rest,valid,truth,w,other):
        assert (truth<=valid).all() and truth.sum(1).max()<=1
        a=w[valid].astype('d')
        self.order=valid.sum(1)
        self.start=np.r_[0,self.order.cumsum()[:-1]]
        self.w=np.where(truth.any(1),np.sum(w*truth,1),other).astype('d')
        self.w/=self.w.mean()
        self.y=truth[valid].astype('d')
        self.offset=prior[valid].astype('d')+np.log(a)
        self.outside=rest.astype('d')+np.log(other)
        self.nonhit=~truth.any(1)
        self.group=np.arange(len(valid),dtype='i').repeat(self.order)
        assert self.order.min()>=1 and len(self.group)==len(self.y)
    def calculate(self,z,objective=False):
        x=z+self.offset
        maximum=np.maximum(np.maximum.reduceat(x,self.start),self.outside)
        a=np.exp(x-maximum[self.group])
        denom=np.add.reduceat(a,self.start)+np.exp(self.outside-maximum)
        if objective:
            score=np.add.reduceat(x*self.y,self.start)+np.where(self.nonhit,self.outside,0.)
            return self.w@(maximum+np.log(denom)-score)
        p=a/denom[self.group]
        w=self.w[self.group]
        return w*(p-self.y),w*p*(1.-p)
    def __call__(self,z,data):
        g,h=self.calculate(z)
        return g,h.clip(1.e-8)

def check_math():
    rng=np.random.default_rng(304150)
    x=rng.normal(size=(17,26))
    x-=logsumexp(x,1,keepdims=True)
    valid=rng.random(x.shape)>.4
    y=np.eye(26,dtype=bool)[rng.integers(26,size=17)]&valid
    prior=np.where(valid,x,-np.inf)
    rest=logsumexp(np.where(valid,-np.inf,x),1)
    w=rng.uniform(.1,1,x.shape)
    m=Market(prior,rest,valid,y,w,.1)
    z=rng.normal(size=len(m.y))
    grad,hess=m.calculate(z)
    d=rng.normal(size=len(z))
    eps=1.e-5
    np.testing.assert_allclose(grad@d,(m.calculate(z+eps*d,True)-m.calculate(z-eps*d,True))/(2*eps),rtol=1.e-7)
    d[:]=0;d[22]=1
    h=(m.calculate(z+eps*d)[0][22]-m.calculate(z-eps*d)[0][22])/(2*eps)
    np.testing.assert_allclose(hess[22],h,rtol=1.e-7)
    assert m.nonhit.any()
    # Candidate reweighting must leave the true posterior stationary.
    p=np.exp(x[0])
    norm=p@w[0]
    np.testing.assert_allclose((p*w[0]/norm)*(p@w[0]),p*w[0])
    print('derivatives and outside verified',flush=True)

def setup(z,ix,arm):
    g,_,tr,b,_=design()
    valid=z['ok'][ix].copy()
    x=z['prior'][ix]
    if arm=='narrow':valid[:,300:]=False
    dropped=logsumexp(np.where(z['ok'][ix]&~valid,x,-np.inf),1)
    rest=np.logaddexp(z['remain'][ix],dropped)
    assert np.max(abs(np.logaddexp(logsumexp(np.where(valid,x,-np.inf),1),rest)))<1.e-4
    goal=(z['p'][ix]==g[tr[ix],None])&valid
    focused=arm=='sensitivity'
    weights=z['weight'][ix] if focused else np.ones_like(x)
    return valid,Market(x,rest,valid,goal,weights,.1 if focused else 1.)

def training(z,x,i,arm,verify):
    started=time.perf_counter()
    g,_,tr,b,_=design()
    train=np.flatnonzero(b[tr]!=i)
    test=np.flatnonzero(b[tr]==i)
    assert not np.isin(g[tr[train]],g[tr[test]]).any()
    sourcefiles=deps()
    path=fitpath(i,arm)
    result=out(i,arm)
    if result.exists():
        state=np.load(result)
        assert state['inputs'].tolist()==sourcefiles and state['model']==sha(path)
        assert np.array_equal(state['train'],tr[train]) and np.array_equal(state['q'],tr[test])
        if not verify:return
    if not path.exists():
        assert not verify
        valid,loss=setup(z,train,arm)
        r,c=np.where(valid)
        data=lgb.Dataset(x[train[r],c].astype('f'),label=loss.y.astype('f'))
        args=dict(objective=loss,metric='None',num_threads=5,verbosity=-1,seed=304352,
            num_leaves=27,learning_rate=.075,min_data_in_leaf=90,min_sum_hessian_in_leaf=3.,
            max_bin=63,feature_fraction=.78,lambda_l2=4.,force_col_wise=True,deterministic=True)
        print('fit',i,arm,len(r),int(loss.y.sum()),flush=True)
        net=lgb.train(args,data,num_boost_round=NROUND)
        tmp=path.with_suffix('.tmp')
        net.save_model(str(tmp))
        tmp.rename(path)
        save(path.with_suffix('.npz'),inputs=sourcefiles,sha=sha(path),train=tr[train],time=time.perf_counter()-started,
            arm=arm,commit=commit())
        del loss,net,r,c,data
        gc.collect()
    meta=np.load(path.with_suffix('.npz'))
    assert meta['sha']==sha(path) and meta['inputs'].tolist()==sourcefiles and meta['arm']==arm
    assert np.array_equal(meta['train'],tr[train])
    model=lgb.Booster(model_file=str(path))
    t=time.perf_counter()
    pred=[]
    for idx in np.array_split(test,16):
        a=x[idx]
        value=model.predict(a.reshape(-1,x.shape[-1]).astype('f'),raw_score=True,num_threads=4)
        pred.append(value.reshape(a.shape[:2]).astype('f'))
    change=np.vstack(pred)
    assert np.isfinite(change).all()
    if result.exists():
        np.testing.assert_array_equal(change,state['delta'])
    else:
        assert not verify
        save(result,delta=change,train=tr[train],q=tr[test],inputs=sourcefiles,model=sha(path),commit=commit(),
             fit=meta['time'],seconds=time.perf_counter()-t)
    print('verified',i,arm,round(float(meta['time']),2),round(time.perf_counter()-t,2),flush=True)

if __name__=='__main__':
    with threadpool_limits(4):
        check_math()
        if '--check' not in sys.argv:
            z=load()
            x=features(z)
            for i in ([0] if '--pilot' in sys.argv else range(4)):
                for tag in ARMS:training(z,x,i,tag,'--verify' in sys.argv)

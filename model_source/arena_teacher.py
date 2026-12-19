"""Strictly cross-fitted, natural 300-way identification. No dev labels, masks or bank."""
import time,json
import numpy as np
import lightgbm as lgb
from scipy.special import softmax
from arena_input import D,R,K,M,SEED,split,save,threadpool_limits
from arena_clock import features

def assemble(q,p,raw,x,r,clock):
    rr=r.astype('f')
    # All features are intrinsic to one request, its candidates, or donor-only priors.
    a=np.concatenate((x.astype('f'),raw,features(q,p,clock),rr.max(2),rr.mean(2),rr.std(2)),axis=2)
    b=a[:,:,[7,9,14,29,61,62,63,64,66,70,80,81]]
    ret=np.concatenate((a,b-b.max(1,keepdims=True),
                        (b-b.mean(1,keepdims=True))/b.std(1,keepdims=True).clip(1e-4)),axis=2)
    assert ret.dtype==np.float32 and np.isfinite(ret).all()
    return ret

def objective(z,d):
    a=softmax(z.reshape(-1,K),axis=1).ravel()
    return a-d.get_label(),(a*(1-a)).clip(1.e-6)

def assignments(f):
    train=np.flatnonzero((f==1)|(f==2))
    rng=np.random.default_rng(SEED)
    b=np.full(len(f),-1)
    for q in (train,np.flatnonzero(f==3),np.flatnonzero(f==4)):
        b[q]=rng.permutation(len(q))%4
    return train,b

def train():
    gallery=np.load(D/'gallery.npz')
    p,raw=gallery['p'],gallery['raw']
    g,f=split()
    learn,b=assignments(f)
    assert not np.load(R/'v319_cohorts/dups.npy')[:M].any()
    clock=dict(np.load(D/'clock.npz'))
    start=time.perf_counter()
    for i in range(0,M,400):
        path=D/f'fields{i}.npz'
        if i+400<=np.min(np.where(f!=0)):continue
        while not path.exists():time.sleep(3)
        rows=np.arange(i,min(i+400,M))
        z=np.load(path)
        a=assemble(rows,p[rows],raw[rows],z['x'],z['r'],clock)
        if i==0:X=np.empty((M,K,a.shape[-1]),'f')
        X[rows]=a
    print('matrix',X.shape,round(time.perf_counter()-start,2),flush=True)
    # Complete slates, skip misses only in the conditional training objective.
    target=(p[learn]==g[learn,None])
    args=dict(objective=objective,metric='None',num_threads=5,verbosity=-1,seed=SEED,
              num_leaves=27,learning_rate=.075,min_data_in_leaf=90,min_sum_hessian_in_leaf=3.,
              max_bin=63,feature_fraction=.78,lambda_l2=4.,force_col_wise=True,deterministic=True)
    for j in range(4):
        if (D/f'base{j}.npz').exists():continue
        tr=(b[learn]!=j)&target.any(1)
        rows=learn[tr]
        hold=np.flatnonzero(b==j)
        assert not np.intersect1d(g[rows],g[hold]).size
        t=time.perf_counter()
        data=lgb.Dataset(X[rows].reshape(-1,X.shape[2]),label=target[tr].ravel().astype('f'))
        model=lgb.train(args,data,num_boost_round=115)
        tm=time.perf_counter()-t
        model.save_model(str(D/f'base{j}.txt'))
        t=time.perf_counter()
        pred=model.predict(X[hold].reshape(-1,X.shape[2]),num_threads=5,raw_score=True)
        pred=pred.reshape(-1,K).astype('f')
        assert np.isfinite(pred).all()
        ti=time.perf_counter()-t
        save('base'+str(j),train=rows,hold=hold,s=pred,fit=tm,infer=ti)
        print('omitted',j,len(rows),len(hold),round(tm,1),round(ti,1),flush=True)
        del data,model

def read():
    g,f=split()
    learn,b=assignments(f)
    s=np.full((M,K),np.nan,'f')
    for j in range(4):
        z=np.load(D/f'base{j}.npz')
        assert np.array_equal(z['hold'],np.flatnonzero(b==j))
        assert not np.intersect1d(g[z['train']],g[z['hold']]).size
        assert np.isin(z['train'],learn).all()
        s[z['hold']]=z['s']
    assert np.isfinite(s[f>0]).all()
    return s

if __name__=='__main__':
    with threadpool_limits(4):train()

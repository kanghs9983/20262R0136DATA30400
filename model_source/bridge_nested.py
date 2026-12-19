"""Nested nominees and cold judges. Exclude BOTH the outer product fold and
the current nuisance fold, including their occurrence in reference memory."""
import time,itertools
import lightgbm as lgb
import numpy as np
from arena_teacher import assemble,objective
from strong_bank import D as BASE,OLD,K,design,markets,prepare,SEED,sha,threadpool_limits
from bridge_embed import save

OUT=BASE/'two_out'
OUT.mkdir(exist_ok=True)

def folder(i):
    dest=OUT/str(i)
    dest.mkdir(exist_ok=True)
    return dest
def stem(i,j):return OUT/('judge'+str(min(i,j))+str(max(i,j)))
def parts(i):return [t for t in range(8) if t//2!=i]

def judges():
    g,f,tr,b,h=design()
    gallery=np.load(OLD/'gallery.npz')
    p,raw=gallery['p'],gallery['raw']
    clock=dict(np.load(OLD/'clock.npz'))
    X=None
    for i,j in itertools.combinations(range(4),2):
        base=stem(i,j)
        if base.with_suffix('.npz').exists():
            assert str(np.load(base.with_suffix('.npz'))['digest'])==sha(base.with_suffix('.txt'))
            continue
        if X is None:
            for a in range(0,int(tr.max())+1,400):
                z=np.load(OLD/f'fields{a}.npz')
                rows=np.intersect1d(tr,np.arange(a,a+400))
                if not len(rows):continue
                y=assemble(rows,p[rows],raw[rows],z['x'][rows-a],z['r'][rows-a],clock)
                if X is None:X=np.empty((len(tr),K,y.shape[2]),'f')
                X[np.searchsorted(tr,rows)]=y
        event=p[tr]==g[tr,None]
        omitted=np.isin(b[tr],[i,j])
        use=~omitted&event.any(1)
        assert not np.intersect1d(g[tr[use]],g[tr[omitted]]).size
        t=time.perf_counter()
        args=dict(objective=objective,metric='None',num_threads=4,verbosity=-1,seed=SEED,
            num_leaves=27,learning_rate=.075,min_data_in_leaf=90,min_sum_hessian_in_leaf=3.,
            max_bin=63,feature_fraction=.78,lambda_l2=4.,force_col_wise=True,deterministic=True)
        data=lgb.Dataset(X[use].reshape(-1,X.shape[2]),label=event[use].ravel().astype('f'))
        model=lgb.train(args,data,num_boost_round=115)
        fit=time.perf_counter()-t
        txt=base.with_suffix('.txt')
        if not txt.exists():model.save_model(str(txt))
        else:assert model.model_to_string()==txt.read_text()
        now=time.perf_counter()
        raw_score=model.predict(X[omitted].reshape(-1,X.shape[-1]),raw_score=True,num_threads=4)
        save(base.with_suffix('.npz'),train=tr[use],hold=tr[omitted],score=raw_score.reshape(-1,K).astype('f'),
             digest=sha(txt),fit=fit,infer=time.perf_counter()-now)
        print('joint exclusions',i,j,len(tr[use]),round(time.perf_counter()-t),flush=True)
        del data,model

def inner(i,view):
    g,f,tr,b,h=design()
    for j,q,bank in markets(view):
        if j not in parts(i):continue
        avail=bank[b[bank]!=i]
        assert not np.intersect1d(tr[b[tr]==i],np.r_[q,avail]).size
        assert not (h[avail]==(j^1)).any()
        assert (f[avail]<3).all()
        yield j,q,avail

def banks():
    for i in range(4):
        dest=folder(i)
        if not (dest/'sources.json').exists():
            prepare(dest,lambda v:inner(i,v))

if __name__=='__main__':
    import sys
    with threadpool_limits(2):
        dict(judges=judges,banks=banks)[sys.argv[1]]()

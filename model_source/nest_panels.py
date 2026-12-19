"""Third-level reconstruction. The only fitting fold for the bottom judge is r.
Each group k is scored from r with its original reference mask. For any excluded
pair i,j the decoder learns from k and r, symmetrically, and never sees i or j."""
import sys,time
import numpy as np
import lightgbm as lgb
from strong_bank import D as BASE,OLD,SEED,M,K,markets,prepare,design,threadpool_limits,sha
from arena_teacher import objective,assemble
from bridge_embed import save
from strong_panel import more
ROOT=BASE/'three_out'
ROOT.mkdir(exist_ok=True)

def folder(r):
    d=ROOT/f'source{r}'
    d.mkdir(exist_ok=True)
    return d
def parts(r):return [j for j in range(8) if j//2!=r]

def bank(r,v):
    g,f,tr,b,h=design()
    for j,q,ref in markets(v):
        if j not in parts(r):continue
        selected=ref[(f[ref]==0)|(b[ref]==r)|(h[ref]==j)]
        assert np.array_equal(np.intersect1d(q,selected),np.intersect1d(q,ref))
        assert not np.intersect1d(tr[~np.isin(b[tr],[r,j//2])],np.r_[q,selected]).size
        assert not (h[selected]==(j^1)).any() and (f[selected]<3).all()
        yield j,q,selected

def judge(r):
    path=folder(r)/'fit.npz'
    if path.exists():
        assert np.load(path)['digest']==sha(path.with_suffix('.txt'))
        return
    g,f,tr,b,h=design()
    c=np.load(OLD/'gallery.npz')
    p,raw=c['p'],c['raw']
    clock=dict(np.load(OLD/'clock.npz'))
    pos=p[tr]==g[tr,None]
    use=(b[tr]==r)&pos.any(1)
    hold=b[tr]!=r
    assert not np.intersect1d(g[tr[use]],g[tr[hold]]).size
    def batches(rows):
        for a in range(0,int(tr.max())+1,400):
            ids=rows[(rows>=a)&(rows<a+400)]
            if not len(ids):continue
            z=np.load(OLD/f'fields{a}.npz')
            yield assemble(ids,p[ids],raw[ids],z['x'][ids-a],z['r'][ids-a],clock)
    x=np.concatenate(list(batches(tr[use])))
    t=time.perf_counter()
    args=dict(objective=objective,metric='None',num_threads=4,verbosity=-1,seed=SEED,
        num_leaves=27,learning_rate=.075,min_data_in_leaf=90,min_sum_hessian_in_leaf=3.,
        max_bin=63,feature_fraction=.78,lambda_l2=4.,force_col_wise=True,deterministic=True)
    train=lgb.Dataset(x.reshape(-1,x.shape[-1]),label=pos[use].ravel().astype('f'))
    model=lgb.train(args,train,num_boost_round=115)
    txt=path.with_suffix('.txt')
    if txt.exists():assert model.model_to_string()==txt.read_text()
    else:model.save_model(str(txt))
    elapsed=time.perf_counter()-t
    t=time.perf_counter()
    del x,train
    scores=np.concatenate([model.predict(u.reshape(-1,u.shape[-1]),raw_score=True,
        num_threads=4).reshape(-1,K).astype('f') for u in batches(tr[hold])])
    assert len(scores)==hold.sum() and np.isfinite(scores).all()
    save(path,train=tr[use],hold=tr[hold],score=scores,digest=sha(txt),fit=elapsed,infer=time.perf_counter()-t)
    print('judge',r,len(tr[use]),round(elapsed,1),flush=True)

def extend(r):
    g,f,tr,b,h=design()
    fit=folder(r)/'fit.npz'
    while not fit.exists():time.sleep(4)
    z=np.load(fit)
    assert z['digest']==sha(fit.with_suffix('.txt'))
    assert (b[z['train']]==r).all() and np.array_equal(z['hold'],tr[b[tr]!=r])
    val=np.full((M,K),np.nan,'f')
    val[z['hold']]=z['score']
    model=lgb.Booster(model_file=str(fit.with_suffix('.txt')))
    more(folder(r),parts(r),([model]*4,val))

if __name__=='__main__':
    with threadpool_limits(2):
        for r in map(int,sys.argv[2:]):
            if sys.argv[1]=='bank':
                dest=folder(r)
                if not (dest/'sources.json').exists():prepare(dest,lambda v:bank(r,v))
            elif sys.argv[1]=='judge':judge(r)
            elif sys.argv[1]=='extend':extend(r)
            else:raise ValueError('bank judge extend')

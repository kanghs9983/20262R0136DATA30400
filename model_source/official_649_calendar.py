"""Frozen v595 purchase clock and v629 regime likelihood for official rows."""
import lightgbm as lgb
import numpy as np
from scipy import sparse
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from official_649_origin import ROOT,T,DIR,inputs,ready,save
from purchase_clock import fit_inputs,clocks,interactions,N,DEV
from unindexed_test import blocks

def marks(m,length):
    day,star,helpful,bought=m.transpose(2,0,1)
    assert np.all((bought==0)|(bought==1))
    t=day.astype('i').astype('datetime64[D]').astype('datetime64[M]').astype('i')
    return [np.clip(t//4-90,0,71),t%12,(star.astype(int)-1)+5*bought.astype(int),
            np.digitize(helpful,[.1,1.,1.6,2.5,4.]),np.digitize(length,[5,12,24,45,90,175])]

def run():
    ids,p,k=inputs()
    paths=[T/(n+'.npz') for n in ('clock','regime')]
    if all(ready(path,ids,p) for path in paths):return
    mem=np.load(DIR/'memory.npz')
    g,group,m0,h=fit_inputs()
    assert np.array_equal(m0,mem['m'][:len(m0)])
    q=mem['query']
    m=mem['m']
    assert np.array_equal(q,np.arange(len(m0)+1,len(m)))
    length=np.diff(sparse.load_npz(DIR/'reviews.npz').indptr).reshape(len(ids),5)
    v=marks(m[q],length)
    z=np.zeros(p.shape,'f');y=np.zeros_like(z)
    old,known=blocks(False)
    folder=ROOT/'v594_clock'
    for j in range(4):
        path=T/f'calendar{j}.npz'
        row,col=np.where((group[p]==j)&~k[p])
        if not ready(path,ids,p):
            tr=np.load(folder/f'peers{j}.npz')['rows']
            assert np.array_equal(tr,np.flatnonzero(group[g]!=j))
            model=lgb.Booster(model_file=str(folder/f'block{j}_1.txt'))
            design=interactions(h,clocks(m,tr)[1],g,tr,crossed=True)
            a,b=np.where((group[old]==j)&~known)
            held=np.load(folder/f'held{j}.npz')
            assert np.array_equal(held['items'],old[a,b])
            check=model.predict(design(old[a[:512],b[:512]],N+DEV+a[:512]%4000),raw_score=True,num_threads=2)
            np.testing.assert_allclose(check,held['values'][:512],atol=1.e-6)
            reg=np.load(ROOT/f'v629_regime/model{j}.npz')
            assert np.array_equal(reg['idx'],np.flatnonzero(group==j))
            grid=np.zeros((50000,64),'f')
            grid[reg['idx']]=reg['catalog']
            pop=reg['pop']
            events=sum(reg[f'table{i}'].T.astype('f')[a] for i,a in enumerate(v)).sum(1)
            for i in range(0,len(row),16384):
                r=row[i:i+16384];c=col[i:i+16384]
                cand=p[r,c]
                z[r,c]=model.predict(design(cand,q[r]),raw_score=True,num_threads=2)
                obs=events[r]
                y[r,c]=logsumexp(grid[cand]+obs,1)-logsumexp(pop+obs,1)
            save(path,qids=ids,p=p,clock=z[row,col],regime=y[row,col])
        else:
            a=np.load(path)
            z[row,col]=a['clock'];y[row,col]=a['regime']
        print('calendar',j,len(row),flush=True)
    for path,val in zip(paths,[z,y]):
        assert np.isfinite(val).all() and not val[k[p]].any() and val[~k[p]].std()>0
        if not ready(path,ids,p):save(path,qids=ids,p=p,x=val)
if __name__=='__main__':
    with threadpool_limits(2):run()

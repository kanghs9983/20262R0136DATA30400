"""Calibrate incremental evidence on the separate 800-product development block only."""
import time
import numpy as np
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
from fusion_benchmark import ROOT,DIR,VEC,LOCAL,FRAG,baseline,VIEWS,ranks,log,prior
from paired_market import gather
from local_postings import N,DEV

CMD='python panel_retrieval.py && python slate_interaction.py && python learn_slate.py && python audit_slate.py'

def calibrate(a,b,p):
    y=p[:DEV]==np.load(LOCAL/'layout.npz')['gold'][N:N+DEV,None]
    use=y.any(1)
    x=np.stack([a[:DEV],b[:DEV]-a[:DEV]],2)[use]
    def fun(w):
        s=x@w
        return (logsumexp(s,1).sum()-s[y[use]].sum()+2*w@w,
                np.einsum('ij,ijk->k',softmax(s,1)-y[use],x)+4*w)
    opt=minimize(fun,[1.,0.],jac=True,method='L-BFGS-B')
    assert opt.success
    return opt.x,int(use.sum())

def offer(c,params,span,residual,cur):
    # Only consider challenger and incumbent with both scores. The neural residual
    # must reverse a decision on which the deployed logit alone abstained.
    mu,sd,beta,cov=params
    x=((c['x']-mu)/sd).clip(-6,6)
    raw=x@beta+span
    items=c['items']
    ok=c['valid']&~c['known']&np.isfinite(residual)
    inside=(items[:,:,None]==cur[:,None,:]).any(2)
    original=np.concatenate([c['protect'],np.zeros_like(ok[:,5:])],1)
    visible=(items[:,:,None]==cur[:,None,5:]).any(2)
    keep=ok&visible&~original
    put=ok&~inside&~original
    out=cur.copy()
    row,i,j=np.where(put[:,:,None]&keep[:,None,:])
    d=x[row,i]-x[row,j]
    se=np.sqrt(((d@cov)*d).sum(1).clip(min=0))
    delta=raw[row,i]-raw[row,j]
    inc=residual[row,i]-residual[row,j]
    # Compare a single proposal on an explicit change in evidence. No cascade.
    yes=(delta<=se)&(delta+inc>se)
    merit=delta+inc-se
    order=np.argsort(-merit[yes],kind='stable')
    h=np.flatnonzero(yes)[order]
    _,first=np.unique(row[h],return_index=True)
    use=h[first]
    block=row[use]
    index=(cur[block]==items[block,j[use],None]).argmax(1)
    assert (index>=5).all()
    out[block,index]=items[block,i[use]]
    return out

def carry(base,p,delta):
    fold=np.load(ROOT/'v235_cold_expansion/conditional.npz')
    span=np.load(ROOT/'v251_conditional_blocks/neural.npz')
    out={}
    for v in VIEWS:
        a=dict(np.load(ROOT/f'v240_cold_capacity/{v}.npz'))
        assert np.array_equal(a['qids'],base['qids']) and np.array_equal(a['qids'],fold['qids'])
        z=gather(a['items'],p,delta)
        x=base[v].copy()
        for k in range(4):
            m=fold['fold']==k
            w=np.load(ROOT/f'v241_cold_uncertainty/fold{k}.npz')
            params=[w[f] for f in ('mu','sd','beta','cov')]
            x[m]=offer({n:value[m] for n,value in a.items()},params,span[v][m],z[m],x[m])
        out[v]=x
    return out

def main():
    a=baseline()
    raw=np.load(DIR/'panel.npz')
    p=raw['pool'][N:]
    log('v289_panel',dict.fromkeys(VIEWS,p[DEV:]),CMD,'catalog only, three protected per channel',
        dict(seconds=float(raw['seconds'])))
    g=np.load(LOCAL/'layout.npz')['gold'][N:]
    ctrl=ranks(p,g)
    for part in ['control','late']:
        z=np.load(DIR/(part+'.npz'))
        r=ranks(z['rank'],g)
        assert np.array_equal((r<=64),(ctrl<=64))
        info={}
        for key,s in [('dev',slice(0,DEV)),('held',slice(DEV,None))]:
            e,f=r[s]<=10,ctrl[s]<=10
            info[key]=dict(hits=int(e.sum()),gain=int((e&~f).sum()),loss=int((f&~e).sum()))
        print(part,info)
        log('v289_'+part,dict.fromkeys(VIEWS,z['rank'][DEV:]),CMD,'catalog only, matched '+part,
            dict(seconds=float(z['seconds']),train=float(z['train'])),info)
        ctrl=r
    start=time.perf_counter()
    old=np.load(DIR/'control.npz')['score']
    new=np.load(DIR/'late.npz')['score']
    w,n=calibrate(old,new,p)
    print('dev coefficients',w,n)
    delta=(new-old)[DEV:]*w[1]
    y=carry(a,p[DEV:],delta)
    log('v290_increment',y,CMD,'conditional cold residual, one protected change',
        dict(seconds=time.perf_counter()-start),dict(weights=w.tolist(),development_rows=n))

if __name__=='__main__':main()

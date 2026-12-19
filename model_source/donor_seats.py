"""Nested decisions on the 10 opposing marginal choices.

When j items have a reference, the price of adding warm j was cold 11-j.
Fit the conditional probability that this pair's hit was on the warm side.
Only a *shared* list intercept may move. Positive gap and ordered rank
slopes guarantee a coherent sequence of ten conditional comparisons."""
import sys,time
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp
from donor_challenge import (D,V,K,datafile,sources,nested,leaders,sha,commit,
                             save,threadpool_limits,design)
from whole_choice import ANCHOR,SOURCE

TAGS=['deep','conditional','direct','background','half_a','half_b']
DEST=D/'seats.npz'
def model(i):return D/f'seats_{i}.npz'
def proof():
    return [sha(x) for x in [SOURCE,ANCHOR,*map(datafile,V)]]

def snapshot(v):
    file=np.load(datafile(v))
    assert file['inputs'].tolist()==sources(v)
    return file['keys'],file['raw'],file['cloud']

take=lambda p,index:np.take_along_axis(p,index,1)
def prepare(a,snap):
    q,p,s,k=[a[t] for t in ['q','p','s','k']]
    assert min(k.sum(1).min(),(~k).sum(1).min())>=K
    hi,lo=leaders(p,k,s),leaders(p,~k,s)
    h,c=take(s,hi),take(s,lo)
    w,z=take(p,hi),take(p,lo)
    diff=h-c[:,::-1]
    assert (np.diff(diff,axis=1)<=0).all()
    key,raw,cloud=snap
    item=50000*q[:,None].astype('i8')+w
    at=np.searchsorted(key,item)
    assert np.array_equal(key[at],item)
    total=lambda mask:logsumexp(np.where(mask,s,-np.inf),1)
    hw,hc=total(k)-h[:,0],total(~k)-c[:,0]
    # No features from the other query view or the held background size.
    x=np.stack([h[:,0]-c[:,0],hw,hc,h[:,0]-h[:,1],c[:,0]-c[:,1],
                h[:,1]-h[:,-1],c[:,1]-c[:,-1]],1)
    def context(scores):
        return np.c_[scores[:,0],scores.max(1),scores[:,1:].mean(1)]
    base=np.c_[x,context(raw[at])]
    controls=np.stack([context(t[at]) for t in cloud])
    assert base.shape[1]==13
    return q,w,z,diff,base,controls

def rows(i,u,v,snaps):return prepare(np.load(nested(i,u,v)),snaps[v])
def inputs(i,snaps):
    # Fit with the extra exclusion in the upstream reader. No outer query
    # or reference may enter the fit, even through a calibration panel.
    g,_,tr,b,h=design()
    parts=[rows(i,u,v,snaps) for u in range(8) if u//2!=i for v in V]
    q,w,z,d,x,c=[np.concatenate(a) for a in zip(*[(*a[:5],a[5][0]) for a in parts])]
    assert np.array_equal(np.sort(q),np.repeat(tr[b[tr]!=i],2))
    assert not np.isin(g[q],g[tr[b[tr]==i]]).any()
    assert not np.isin(w,g[tr[b[tr]==i]]).any()
    a=w==g[q,None]
    t=z[:,::-1]==g[q,None]
    assert ((a|t).sum(1)<=1).all()
    r,j=np.where(a|t)
    return (q[r],j,d[r,j].astype(float),np.c_[x,c][r].astype(float),a[r,j].astype(float))

def fit(i,snaps,sig):
    t=time.perf_counter()
    q,j,d,x,y=inputs(i,snaps)
    mean=x.mean(0)
    std=x.std(0).clip(.01)
    x=((x-mean)/std).clip(-5,5)
    smooth=np.log((10-j)/(1.+j))
    params=[]
    for n in (7,13,x.shape[1]):
        X=np.c_[d,smooth,np.ones(len(y)),x[:,:n]]
        start=np.zeros(X.shape[1])
        start[0]=1.
        def objective(w):
            pred=X@w
            value=np.logaddexp(0.,pred).sum()-pred@y
            reg=w-start
            return value+16*reg@reg,X.T@(expit(pred)-y)+32*reg
        opt=minimize(objective,start,jac=True,method='L-BFGS-B',
                     bounds=[(.05,None),(0.,None)]+[(None,None)]*(len(start)-2),
                     options=dict(maxiter=250))
        assert opt.success
        params.append(np.pad(opt.x,(0,x.shape[1]-n)))
    save(model(i),q=q,mean=mean,std=std,w=params,sig=sig,
         seconds=time.perf_counter()-t,commit=commit())

def decide(m,d,x,c):
    j=np.arange(10)
    odds=np.log((10-j)/(1.+j))
    out=[]
    for t,u in [(0,0),(1,0),(2,0),(2,1),(2,2)]:
        w=m['w'][t]
        Z=((np.c_[x,c[u]].astype(float)-m['mean'])/m['std']).clip(-5,5)
        score=d*w[0]+odds*w[1]+(w[2]+Z@w[3:])[:,None]
        assert (np.diff(score,axis=1)<=1e-6).all()
        out.append(score)
    return np.stack(out)

def run(replay):
    q=np.load(SOURCE)['q']
    g,_,tr,b,h=design()
    assert np.array_equal(q,np.tile(tr,2))
    snaps={v:snapshot(v) for v in V}
    sig=proof()
    scores=np.full((len(TAGS)-1,len(q),K),np.nan,'f')
    src=np.load(SOURCE)
    anchor=np.load(ANCHOR)
    p,k,order=src['p'],src['k'],anchor['orders'][-1]
    assert np.array_equal(q,anchor['q'])
    known=take(k,order)
    original=take(p,order)
    count=known[:,:10].sum(1)
    def first(mask):
        return take(original,np.argsort(~mask,axis=1,kind='stable')[:,:10])
    w,z=first(known),first(~known)
    for i in range(4):
        if not model(i).exists():
            assert not replay
            fit(i,snaps,sig)
        m=dict(np.load(model(i)))
        assert m['sig'].tolist()==sig and not (b[m['q']]==i).any()
        for u in (2*i,2*i+1):
            for v,ix in zip(V,np.split(np.arange(len(q)),2)):
                a,r,_,d,x,c=rows(i,u,v,snaps)
                t=ix[h[q[ix]]==u]
                assert np.array_equal(a,q[t]) and np.array_equal(w[t],r)
                assert np.array_equal(count[t],(d>0).sum(1)) or (
                    ((d>0).sum(1)<=count[t])&((d>=0).sum(1)>=count[t])).all()
                y=decide(m,d,x,c)
                np.testing.assert_allclose(y[:,:1],decide(m,d[:1],x[:1],c[:,:1]),atol=1e-6)
                scores[:,t]=y
        print('outer',i,'risk pairs',len(m['q']),'gap slope',m['w'][:,0].round(3),flush=True)
    assert np.isfinite(scores).all()
    sizes=np.concatenate([count[None],(scores>0).sum(2)]).astype('i')
    # Keep relative within-role order. Top-10 membership, not the order of
    # display within it, is the objective. Rank all 300 with stable tails.
    ranks=np.empty((len(TAGS),*order.shape),'i2')
    iw=known.cumsum(1)
    ic=(~known).cumsum(1)
    for t,n in enumerate(sizes):
        live=np.where(known,iw<=n[:,None],ic<=10-n[:,None])
        assert (live.sum(1)==10).all()
        ranks[t]=take(order,np.argsort(~live,axis=1,kind='stable'))
    assert np.array_equal(order,ranks[0])
    sig+=[sha(model(i)) for i in range(4)]
    if DEST.exists():
        prev=np.load(DEST)
        assert prev['proof'].tolist()==sig and prev['tags'].tolist()==TAGS
        assert np.array_equal(prev['ranks'],ranks)
        np.testing.assert_allclose(scores,prev['scores'],atol=1e-6)
    else:
        assert not replay
        save(DEST,q=q,sizes=sizes,ranks=ranks,scores=scores,tags=TAGS,proof=sig,commit=commit())
    print('locked',sha(DEST)[:12],flush=True)

if __name__=='__main__':
    with threadpool_limits(2):run('--replay' in sys.argv)

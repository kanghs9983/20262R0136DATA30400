"""Evaluate two frozen readers on the same hard cold menus. No historical validation labels."""
import sys,time,hashlib
import numpy as np
from sklearn.preprocessing import normalize
from scipy.special import log_softmax
from donor_reader import OUT,verified,data,stamp,sha,vectors,CAT,menus,design,threadpool_limits
from background_metric import F,register,fit,order,ci

TAGS=['prior','frozen','blocked','open','both']
def compare(old,r):
    d=(r<=10).astype(int)-(old<=10)
    return dict(new=int((d==1).sum()),lost=int((d==-1).sum()),net=int(d.sum()),ci=ci(d))
def folds(groups,y,products):
    for c in np.unique(groups):
        rows=np.flatnonzero(groups==c)
        for hold in np.array_split(np.random.default_rng(30104+int(c)).permutation(rows),4):
            tr=np.setdiff1d(rows,hold)
            assert not np.intersect1d(products[tr],products[hold]).size
            yield tr[y[tr].any(1)],hold
def measure(x0,cat,items):
    out=[]
    for a in range(0,len(items),48):
        sl=slice(a,a+48)
        out.append(np.einsum('ij,ikj->ik',x0[sl],cat[items[sl]]))
    return np.vstack(out)
def run(check):
    tic=time.perf_counter()
    receipt=verified()
    g,d,q,t=data()
    q2,p,s,ok,items,_,view=menus()
    assert np.array_equal(q,q2)
    items=items[:,:100]
    base=vectors('fit',len(t)).astype('f')
    center=base[d].mean(0)
    sig=stamp()+[receipt,hashlib.sha256(base[d].tobytes()).hexdigest()]
    cat=normalize(np.load(CAT).astype('f').mean(1))
    old=order(s,(p==g[q,None])&ok,ok)
    y=items==g[q,None]
    valid=y.any(1)
    assert np.array_equal(valid,old<=100)
    assert (old<=10).sum()==4070
    prior=log_softmax(-np.sort(-np.where(ok,s,-np.inf).astype('d'),1)[:,:100],1)
    info=dict(n=len(q),seals=[],direct={})
    elapsed=peak=0.
    scores=[]
    for tag in TAGS[1:4]:
        if tag=='frozen':
            u=base[q]
        else:
            path=OUT/(tag+'.npz')
            z=np.load(path)
            assert np.array_equal(q,z['q']) and z['sig'].tolist()==sig
            assert str(z['checkpoint'])==sha(OUT/(tag+'.pt'))
            info['seals'].append(sha(path))
            elapsed+=float(z['seconds']+z['train_s'])
            peak=max(peak,float(z['peak']))
            u=z['u']
        logits=measure(normalize(u-center),cat,items)
        direct=np.where(valid,order(logits,y,np.ones_like(y)),old)
        info['direct'][tag]=dict(hits=int((direct<=10).sum()),**compare(old,direct))
        scores.append(logits)
    x=np.stack(scores,-1).astype('d')
    x-=x.mean(1,keepdims=True)
    groups=2*design()[-1][q]+view
    splits=list(folds(groups,y,g[q]))
    assert np.array_equal(np.sort(np.concatenate([a for _,a in splits])),np.arange(len(q)))
    ranks=[old]
    for tag,cols in zip(TAGS[1:],[[0],[0,1],[0,2],[0,1,2]]):
        feats=np.ascontiguousarray(x[:,:,cols])
        pred=np.full_like(prior,np.nan)
        for train,hold in splits:
            w=fit(prior[train],feats[train],y[train],np.ones_like(y[train]))
            pred[hold]=prior[hold]+feats[hold]@w
        assert np.isfinite(pred).all()
        r=np.where(valid,order(pred,y,np.ones_like(y)),old)
        delta=(r<=10).astype(int)-(old<=10)
        hit=delta>0
        gain=float(((log_softmax(pred,1)-prior)*y).sum())
        perm=np.argsort(-pred,axis=1,kind='stable')[:,:10]
        ans=dict(**compare(old,r),gain=round(gain,4),early=int(((old<=5)&(delta<0)).sum()),
            mid=int((hit&(old>20)).sum()),deep=int((hit&(old>50)).sum()),
            swap=int((perm>=10).any(1).sum()),views=[int(delta[view==j].sum()) for j in (0,1)])
        ranks.append(r)
        print(tag,ans,flush=True)
        info[tag]=ans
    info['paired']=compare(ranks[2],ranks[3])
    z=info['open']
    info['advance']=z['net']>=15 and z['mid']>=5 and all(
        z[k]>max(info['frozen'][k],info['blocked'][k],0) for k in ('net','gain'))
    print('direct restricted to prior 100',info['direct'],'paired',info['paired'],'advance',info['advance'])
    register(out=F/'donor_contrast.json',key='donor_contrast_',scope='training_mirrors',tags=TAGS,q=q,
        ranks=np.stack(ranks),width=600,notes=info,
        command='python donor_reader.py open && python donor_reader.py blocked && python donor_contrast.py',
        compute=elapsed+time.perf_counter()-tic,peak=peak,check=check)

if __name__=='__main__':
    with threadpool_limits(2):
        run('--verify' in sys.argv)

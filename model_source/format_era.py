"""v357. Does the formatting of a listing add time information after v355?
No raw words, names, identifier patterns or listing order are model inputs.
"""
import time,re,json
from pathlib import Path
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from main import words,records
from blocked_neighbors import OUT,N,H,FAMILY,LOCAL
from blocked_ledger import record
from audit_local_index import difference
from exchange_benchmark import ranks
from sklearn.model_selection import KFold

CMD='python format_era.py'
DEV=H-N
BUCKETS=8

def summarize(raw):
    s=words(raw)
    tokens=s.split()
    n=max(len(tokens),1)
    ln=max(len(s),1)
    lengths=[len(w) for w in tokens]
    return [len(raw) if isinstance(raw,list) else 0,len(s),len(tokens),sum(lengths)/n,max(lengths,default=0),
            sum(w.isupper() for w in tokens)/n,sum(w.istitle() for w in tokens)/n,
            sum(w.islower() for w in tokens)/n,sum(c.isdigit() for c in s)/ln,
            sum(c.isupper() for c in s)/ln, (len(s)-len(s.encode('ascii','ignore')))/ln,
            len(re.findall(r'\s{2,}',s)),len(re.findall(r'(?<=[a-z])[A-Z]',s)),
            len(set(tokens))/n]+[s.count(c) for c in ' ,!()|[]:.-+_/&%*™®【•\n']

def catalog():
    dest=OUT/'format.npy'
    if not dest.exists():
        docs=records(Path('data/catalog.json'))
        a=np.asarray([[summarize(r[k]) for k in ('title','features','description')] for r in docs],'f')
        np.save(dest,a.reshape(50000,-1))
    return np.load(dest)

def train():
    dest=OUT/'era.npz'
    if dest.exists():return
    t=time.perf_counter()
    x=catalog()
    gold=np.load(LOCAL/'layout.npz')['gold']
    assert len(gold)==len(np.unique(gold))==H+4000
    dates=np.load(FAMILY/'local.npz')['meta'][:len(gold),:,0]
    prep=time.perf_counter()-t
    labels=[];pred=[];timings=[];gains=[];bins=[]
    for j,stat in enumerate([dates.min(1),np.median(dates,1),np.ptp(dates,axis=1)]):
        edges=np.quantile(stat[:N],np.arange(1,BUCKETS)/BUCKETS)
        y=np.searchsorted(edges,stat).astype('i')
        t=time.perf_counter()
        model=lgb.LGBMClassifier(n_estimators=72,num_leaves=15,min_child_samples=80,
                reg_lambda=4.,learning_rate=.075,random_state=304357,n_jobs=5,verbosity=-1,force_col_wise=True)
        model.fit(x[gold[:N]],y[:N])
        elapsed=time.perf_counter()-t
        model.booster_.save_model(str(OUT/f'era{j}.txt'))
        t=time.perf_counter()
        probs=model.predict_proba(x)
        bg=np.bincount(y[:N],minlength=BUCKETS)/N
        assert np.all(bg>0)
        logratio=np.log(.1+.9*probs/bg)
        gains.append([float(logratio[gold[q],y[q]].mean()) for q in (slice(N,H),slice(H,None))])
        pred.append(logratio.astype('f'))
        labels.append(y)
        bins.append(edges)
        timings.append([elapsed,time.perf_counter()-t])
    np.savez(dest,ll=pred,bucket=labels,times=timings,gains=gains,bins=bins,prep=prep)
    print('mean held log gains',np.round(gains,3))

def evidence(era,p,q):
    return np.mean([s[p,y[q,None]] for s,y in zip(era['ll'],era['bucket'])],axis=0)

def weight(s,x,p,g):
    y=p==g[:,None]
    usable=y.any(1)
    a=np.stack([s,x],2)[usable].astype('d')
    target=y[usable]
    def obj(w):
        z=a@w
        return (logsumexp(z,axis=1).sum()-z[target].sum()+2*w@w,
                np.einsum('ij,ijk->k',softmax(z,axis=1)-target,a)+4*w)
    fit=minimize(obj,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(.1,None),(0,None)])
    assert fit.success
    return float(fit.x[1]/fit.x[0])

def run():
    train()
    t=time.perf_counter()
    era=np.load(OUT/'era.npz')
    pair=np.load(OUT/'store_pair.npz')
    q=np.arange(N,H+4000)
    p=pair['pool'];s=pair['on']
    g=np.load(LOCAL/'layout.npz')['gold'][q]
    x=evidence(era,p,q)
    weights=np.zeros(len(q))
    for fit,val in KFold(5,shuffle=True,random_state=304357).split(q[:DEV]):
        assert not np.intersect1d(g[fit],g[val]).size
        weights[val]=weight(s[fit],x[fit],p[fit],g[fit])
    w=weight(s[:DEV],x[:DEV],p[:DEV],g[:DEV])
    weights[DEV:]=w
    def order(h):return np.take_along_axis(p,np.argsort(-h,axis=1,kind='stable'),axis=1)
    base=pair['rank']
    assert np.array_equal(order(s),base)
    pred=order(s+x*weights[:,None])
    # Negative control never feeds scores, fitting or adoption.
    perm=np.r_[np.roll(q[:DEV],DEV//2),np.roll(q[DEV:],2000)]
    shuffled=order(s+evidence(era,p,perm)*weights[:,None])
    np.savez(OUT/'era_rank.npz',rank=pred,w=weights,delta=x*weights[:,None],rotated=shuffled)
    times=dict(train=float(era['times'][:,0].sum()),seconds=float(era['times'][:,1].sum()+time.perf_counter()-t),
               preparation=float(era['prep']),scope='three formatting models plus grouped development calibration and negative control')
    for name,part in [('development',slice(0,DEV)),('historical',slice(DEV,None))]:
        neg=difference(ranks(shuffled[part],g[part]),ranks(base[part],g[part]))
        print('rotation',name,neg,'weight',round(w,4))
        record('v357_era',q[part],pred[part],base[part],'v355_store',CMD,times,
               'Catalog typography only to predict review era beyond neighbor evidence',name,
               dict(weight=w,rotation=neg,log_gains=era['gains'].tolist()))
if __name__=='__main__':
    with threadpool_limits(4):run()

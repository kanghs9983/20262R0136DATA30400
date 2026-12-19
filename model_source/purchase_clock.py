"""v592-593. Matched listing swaps to isolate five-event purchase dynamics.
The observation horizon and vote normalizer are learned only on the fit
block. No development or historical label enters the four catalog models.
"""
import json,time,sys
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from large_geometry import route,original
from reference_verifier import save
from unindexed_test import blocks,gate
from v522_benchmark import N,DEV,ROOT,OUT,LOCAL,VIEWS

CROSS='--cross' in sys.argv
T=ROOT/('v594_clock' if CROSS else 'v592_clock')
T.mkdir(exist_ok=True)
CMD='python purchase_clock.py'
KEYS=('v592_era_control','v593_purchase_clock')
if CROSS:
    KEYS=('v594_cross_era','v595_cross_activity')
    CMD+=' --cross'

def inputs():
    g,fold=route()
    m=np.load(ROOT/'v558_identity/metadata.npz')
    assert np.array_equal(m['g'][:-1],np.load(LOCAL/'layout.npz')['gold'])
    x=m['m'][:-1]
    fmt=np.load(ROOT/'v348_neighbors/format.npy').reshape(50000,3,-1)
    store=np.load(ROOT/'v332_family/local.npz')['store']
    return g,fold,x,fmt,store

def audit(g,m,f,s):
    md=np.median(m[:N,:,0],axis=1)
    yr=(1970+md/365.2425).astype(int)
    no=f[g,2,1]==0
    # Unique adjacent products within each seller. No pair uses a label at scoring time.
    order=np.argsort(s[g],kind='stable')
    l,r=order[:-1],order[1:]
    ok=(s[g[l]]==s[g[r]])&(no[l]!=no[r])
    win=(md[l]-md[r])*np.where(no[l],1,-1)>0
    a=dict(no_desc_by_year={int(y):[int((yr==y).sum()),int((no&(yr==y)).sum())]
                            for y in np.unique(yr)},store_discordant=int(ok.sum()),
           later_when_missing=int((ok&win).sum()))
    verified=m[:N,:,3].sum(1)
    a['median_span_days']={int(j):float(np.median(np.ptp(m[:N,:,0][verified==j],axis=1)))
                           for j in np.unique(verified)}
    path=T/'fit_audit.json'
    if path.exists():assert json.loads(path.read_bytes())==json.loads(json.dumps(a))
    else:path.write_text(json.dumps(a,indent=2))

def clocks(m,tr):
    z=m[np.arange(len(m))[:,None],np.argsort(m[:,:,0],axis=1)]
    day,stars,votes,verified=z.transpose(2,0,1)
    end=day[tr].max()
    ages=np.maximum(0,end-day)
    gaps=np.diff(day,axis=1)
    span=day[:,-1]-day[:,0]
    simple=np.column_stack([ages[:,0],ages[:,2],ages[:,-1],span])
    # Background response at a similar time and purchase status.
    edges=np.quantile(day[tr],np.linspace(.02,.98,49))
    bucket=2*np.searchsorted(edges,day)+verified.astype(int)
    b=bucket[tr].ravel()
    bg=(np.bincount(b,weights=votes[tr].ravel(),minlength=100)+10*votes[tr].mean())/(np.bincount(b,minlength=100)+10)
    resid=votes-bg[bucket]
    pos=(day-day[:,:1])/(span[:,None]+1)
    v=verified.sum(1)
    close=(gaps<30)
    mass=(1-verified)
    # Differences between early unverified bursts and sustained buyer activity.
    extra=np.column_stack([v,(verified[:,:2]-verified[:,-2:]).mean(1),
        (mass*pos).sum(1)/np.maximum(1,5-v),gaps.min(1),gaps.max(1)/(span+1),
        close.sum(1),(close*mass[:,1:]*mass[:,:-1]).sum(1),pos[:,1:4],
        span/(ages[:,0]+30),np.log1p(ages[:,1:4]),resid.mean(1),resid.std(1),
        resid.max(1),resid.min(1),(votes==0).sum(1),
        (resid*(pos-pos.mean(1,keepdims=True))).mean(1),
        (stars*resid).mean(1),stars.mean(1),stars.std(1)])
    return simple.astype('f'),np.column_stack([simple,extra]).astype('f')

def fit_inputs():
    g,group,m,f,s=inputs()
    audit(g,m,f,s)
    # Compact catalog-only formatting. Models can never memorize seller names.
    h=f[:,:,[1,2,4,5,6,7,8,10,11,12,13,14,15,16,19,20,21,24,26]].reshape(len(f),-1)
    h=np.column_stack([h,np.log1p(np.bincount(s)[s])]).astype('f')
    return g,group,m,h

def peers(g,group,d,j):
    path=ROOT/'v594_clock'/f'peers{j}.npz'
    rows=np.flatnonzero(group[g]!=j)
    assert not np.intersect1d(g[rows],np.flatnonzero(group==j)).size
    if path.exists():
        z=np.load(path)
        assert np.array_equal(z['rows'],rows)
        return rows,z['nb']
    u=d[g[rows]]
    # Four local competitors at fixed semantic depths.
    nb=[]
    for a in range(0,len(u),192):
        sim=u[a:a+192]@u.T
        sim[np.arange(len(sim)),a+np.arange(len(sim))]=-np.inf
        ix=np.argpartition(-sim,31,axis=1)[:,:32]
        order=np.argsort(-np.take_along_axis(sim,ix,1),axis=1)
        nb.append(rows[np.take_along_axis(ix,order[:,[0,2,7,31]],1)])
    result=np.vstack(nb)
    if CROSS:save(path,rows=rows,nb=result)
    return rows,result

def interactions(h,events,g,tr,*,crossed):
    # Exact assignment swaps have zero information in every single input.
    # Centered products allow the very first tree split to measure dependence.
    def standardized(a,i):
        b=a[i]
        return np.clip((a-b.mean(0))/(b.std(0)+1e-5),-4,4)
    listing=np.column_stack([np.log1p(h[:,0]),np.log1p(h[:,19]),h[:,38]==0,
                             h[:,7]>0,h[:,-1]])
    left=standardized(listing,g[tr])
    right=standardized(events,tr)
    def design(doc,q):
        base=np.column_stack([h[doc],events[q]])
        if not crossed:return base
        cross=(left[doc,:,None]*right[q,None,:]).reshape(len(q),-1)
        return np.column_stack([base,cross])
    return design

def run():
    if all((OUT/(key+'.json')).exists() for key in KEYS):return
    g,group,m,h=fit_inputs()
    p,k=blocks(True)
    _,d=original()
    out=np.zeros((len(KEYS),*p.shape),'f')
    fit=np.zeros(2);pred=np.zeros(2)
    for j in range(4):
        path=T/f'dev{j}.npz'
        row,col=np.where((group[p]==j)&~k)
        if not path.exists():
            t=time.perf_counter()
            tr,nb=peers(g,group,d,j)
            a=np.repeat(tr,4);b=nb.ravel()
            assert (a!=b).all() and np.isin(b,tr).all()
            # Swapped and true assignments have identical per-product marginals.
            q=np.r_[a,b,a,b];doc=g[np.r_[a,b,b,a]]
            y=np.repeat([1,0],len(q)//2)
            feats=clocks(m[:N+DEV],tr)
            prep=time.perf_counter()-t
            values=[];training=[];inference=[]
            for i,events in enumerate(feats):
                t=time.perf_counter()
                design=interactions(h,events,g,tr,crossed=CROSS)
                data=design(doc,q)
                model=lgb.train(dict(objective='binary',num_threads=3,verbosity=-1,
                    learning_rate=.075,num_leaves=16,min_data_in_leaf=150,
                    lambda_l2=4.,seed=304592,force_col_wise=True),
                    lgb.Dataset(data,label=y),num_boost_round=100)
                model.save_model(str(T/f'block{j}_{i}.txt'))
                training.append(time.perf_counter()-t+prep)
                t=time.perf_counter()
                x=design(p[row,col],N+row%DEV)
                values.append(model.predict(x,raw_score=True,num_threads=3))
                if CROSS:assert model.num_trees()>1 and np.std(values[-1])>.001
                inference.append(time.perf_counter()-t)
            save(path,values=values,training=training,inference=inference,items=p[row,col])
        z=np.load(path)
        assert np.array_equal(z['items'],p[row,col])
        fit+=z['training'];pred+=z['inference']
        out[:,row,col]=z['values']
        print('omitted block',j,'pairs',len(row),flush=True)
    for i,key in enumerate(KEYS):
        gate(key,T,out[i],CMD,('Explicit interactions. ' if CROSS else '')+('Matched listing chronology control' if not i else
            'Matched listing purchases, censored exposure and vote decay'),
            float(pred[i]),float(fit[i]),details={'omitted_blocks':4,'std':float(out[i][~k].std())})
    # Only an actual gain over the chronological control would support the mechanism.
    report={}
    for label,key in zip(('clock_only','full'),KEYS):
        rec=json.loads((OUT/(key+'.json')).read_bytes())['details']
        report[label]={v:[rec['views'][v]['change']['net'],rec['views'][v]['gain']] for v in VIEWS}
    print(report,flush=True)
    (T/'comparison.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    with threadpool_limits(3):run()

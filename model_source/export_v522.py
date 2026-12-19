"""Export v522 using only local frozen parameters and the v401 test anchor.

Recheck both paired predictions before opening the output CSV. Use full
test-cohort prices exactly once, then the same per-query odds correction
as full_shift.py. No selection, training or submission.
"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from official_522_inputs import OUT,C,L,save
from release_clock import (DIR,ARCH,ORIG,DEST,source,stack,load,select,weights,
                           records,DATA,read_anchors,sha,export)
from verify_v401 import params,OUT as PANELS
from v401_benchmark import OUT as LOG,ROOT,LOCAL,VIEWS,champion
from transport_final_policy import conditions
from robust_trade import compare as margins
from conditional_frontier import snapshot,intervene
from wide_consensus import compare
from choice_fusion import lookup
from type_protection import policy
from outside_pressure import clear
from fusion_benchmark import prior
from omitted_gate import DEST as OLD
from background_retrieval import OUT as REVERSE,TEMP
KEY='v522_odds'

def anchor():
    cfg=json.loads(Path('releases/v401_overlap/submission_check.json').read_bytes())
    csv=Path(cfg['submission'])
    assert sha(csv)==cfg['sha256']['submission']
    mem=np.load(DIR/'memory.npz')
    ids=mem['qids'];known=mem['inv']>=0
    cat=np.array([row['item_id'] for row in records(DATA/'catalog.json')])
    assert len(cat)==len(np.unique(cat))==50000 and len(ids)==len(np.unique(ids))==19858
    base=read_anchors(csv,ids,cat)
    assert np.array_equal(base,load(PANELS/'predictions.npz',ids)['final'])
    return ids,cat,known,base,cfg

def frontier(c,tr,base):
    p=c['items']
    eq=base[:,5:,None]==p[:,None,:]
    i=eq.argmax(2)
    valid=tr['measured']&~c['known']&c['valid']
    valid[:,:5]&=~c['protect']
    drop=eq.any(2)&np.take_along_axis(valid,i,1)
    put=valid&~(p[:,:,None]==base[:,None,:]).any(2)
    ok=drop[:,:,None]&put[:,None,:]
    low,_=margins(tr,i,ok)
    return dict(p=p,i=i,ok=ok,low=low,anchor=base)

def neutral(x):
    return x[:,:,1:5]+x[:,:,5:9],x[:,:,9:13]+x[:,:,13:17]

def context(x,raw):
    c,b=neutral(x)
    w=softmax(.25*(c[:,:,0]+b[:,:,0]),1).astype('d')
    def center(z):return z-(w[:,:,None]*z).sum(1,keepdims=True)
    a=center(np.dstack([c,b]).astype('d'))
    y=center(raw.astype('d'))
    wa=(w[:,:,None]*a).transpose(0,2,1)
    return (y-a@np.linalg.solve(wa@a+.025*np.eye(8),wa@y)).astype('f')

def prepare():
    """Rebuild the exact archive uncertainty and the first two retrieval channels."""
    ids,cat,known,base,cfg=anchor()
    if (OUT/'frontier.npz').exists():return
    c=dict(np.load(ARCH/'case.npz'))
    assert np.array_equal(c['qids'],ids) and np.array_equal(known[c['items']],c['known'])
    fit=np.load(ARCH/'model.npz')
    theta=[fit[k] for k in ('mu','sd','beta','cov')]
    w=weights()
    d,t,bias=params()
    span=np.load(DIR/'spans.npy')
    dense=np.load(DIR/'vectors.npz')['rank']
    z=load(PANELS/'panels.npz',ids)
    cat=stack(ORIG/'catalog',256,ids)
    cov=[];features=[]
    for i in range(0,len(ids),384):
        sl=slice(i,i+384)
        data=load(ORIG/'pairs'/f'{i:05d}.npz',ids[sl])
        shift=load(DEST/'evidence'/f'{i:05d}.npz',ids[sl])
        case=select(c,sl)
        tr=conditions(case,theta,span[sl],dense[sl],data,w)
        p=case['items']
        tr['inc']=shift['complete'][:,64:]+np.einsum('ijk,ik->ij',d[p],z['query'][sl])*t-bias[p]
        cov.append(frontier(case,tr,base[sl]))
        # Catalog and wide columns only, both defined for every candidate.
        idx=np.argsort(-shift['score'],1,kind='stable')
        block=[known[z['p'][sl]].astype('f')]
        for r,s in [(cat['rank'][sl],cat['score'][sl]),
                    tuple(np.take_along_axis(shift[k],idx,1) for k in ['pool','score'])]:
            vals=lookup(z['p'][sl],r,s)
            real=np.isfinite(vals)
            a=np.where(real,vals,s[:,-1:])
            for part in [known[z['p'][sl]],~known[z['p'][sl]]]:
                block.extend([part*np.clip(a+5,-6,9),part*real,
                              part*np.maximum(0,a+2),part*np.maximum(0,-5-a)])
        features.append(np.stack(block,2).astype('f'))
    h,x=source(ids,'v119');r,y=source(ids,'v121')
    assert np.array_equal(h,r)
    save(OUT/'heads.npz',qids=ids,items=h,x=x,y=y)
    save(OUT/'neutral.npz',qids=ids,x=np.vstack(features))
    save(OUT/'frontier.npz',qids=ids,**{k:np.vstack([r[k] for r in cov]) for k in cov[0]})
    print('v401 official uncertainty and heads',len(ids),flush=True)

def calibrated(p,known,bundle,joint):
    mean=np.zeros(p.shape,'d')
    folds=np.zeros((5,*p.shape),'f')
    for key,features in [('v435_bundle',bundle),('v484_joint',joint)]:
        a=np.load(LOG/(key+'.npz'))
        x=np.concatenate([features*part[:,:,None] for part in [~known[p],known[p]]],2).astype('f')
        mean+=x@a['beta']
        for i,b in enumerate(a['folds']):folds[i]+=x@b
    return mean,folds

def predict(anchor,heads,f,known,p,s,delta,folds):
    assert np.array_equal(anchor,f['anchor'])
    cold,_=intervene(f,lookup(f['p'],p,delta),lookup(f['p'],p,s))
    warm,_=compare(anchor,heads,p,s,folds,known)
    out=policy(anchor,cold,warm,known)
    assert np.array_equal(out[:,:5],anchor[:,:5])
    assert ((out!=anchor).sum(1)<=1).all()
    assert (np.diff(np.sort(out,1),1)>0).all()
    return out

def posterior(p,base,price,mean):
    w=np.load(OLD/'market_params.npz')['w']
    previous=base*w[0]-w[1]-price
    a=np.load(LOG/'v485_joint_market_main.npz')['w']
    assert np.array_equal(a,np.load(LOG/'v485_joint_market_alternate.npz')['w'])
    cost,_=clear(p,base+mean,a)
    s=(base+mean)*a[0]-a[1]-cost
    return s,s-previous

def verify():
    from context_mixture import Bundle
    from selection_transfer import Joint,Contrast
    from conditional_frontier import TRACE
    ids,g,a,_=champion()
    ref=np.load(LOG/(KEY+'.npz'))
    verified={}
    b,j=Bundle(),Joint(Contrast())
    for v in VIEWS:
        f=snapshot(v)
        c=dict(np.load(ROOT/f'v240_cold_capacity/{v}.npz'))
        tr=dict(np.load(TRACE/f'{v}.npz'))
        from conditional_era import clocks
        from template_calendar import OUT as CLOCK
        from local_postings import N,DEV
        m0,m1=clocks(c['items'],N+DEV+np.arange(len(ids)))
        sl=slice(0,53) if v=='main' else slice(53,106)
        stores=np.load(TRACE/'complete.npz')['inc'][:,sl]
        wt=np.load(TRACE/'conditional.npz')['theta']
        d,t,bias=params()
        q=np.load(CLOCK/'density.npz')['query'][N+DEV:]
        tr['inc']=m0*wt[0]+m1*wt[1]+stores*wt[2]+np.einsum('ijk,ik->ij',d[c['items']],q)*t-bias[c['items']]
        rebuilt=frontier(c,tr,a[v])
        assert all(np.array_equal(f[k],x) for k,x in rebuilt.items())
        m=np.load(OLD/f'pressure_{v}.npz')
        p=m['p']
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        raw=np.dstack([np.load(ROOT/path/f'pred_{v}_False.npz')['x'] for path in
                         ('v408_align','v411_phrase')]+[10*np.load(ROOT/'v414_partial/analysis_False.npz')['x'][
                             :,slice(0,300) if v=='main' else slice(300,600),2]])
        control=np.load(ROOT/f'v310_exchange/panel_held_{v}.npz')['x']
        bundle=b(p,np.arange(len(ids))+N+DEV,known[p],v,False)
        np.testing.assert_allclose(context(control,raw),bundle[:,:,:3],atol=1e-6)
        joint=j(p,np.arange(len(ids))+N+DEV,known[p],v,False)
        mean,folds=calibrated(p,known,bundle,joint)
        chk=np.load(LOG/f'v486_joint_incumbent_jackknife_{v}.npz')
        np.testing.assert_allclose(mean,chk['mean'],atol=1.e-6)
        np.testing.assert_allclose(folds,chk['folds'],atol=1.e-6)
        s,delta=posterior(p,m['score'],m['price'],mean)
        np.testing.assert_allclose(s,np.load(LOG/f'v485_joint_market_{v}.npz')['s'],atol=1.e-6)
        y=predict(a[v],prior(v,ids),rebuilt,known,p,s,delta,folds)
        assert np.array_equal(y,ref[v])
        verified[v]={KEY:int((y==g[:,None]).any(1).sum())}
        print('exact matched decisions',v,len(g),verified[v],flush=True)
    (OUT/'verified.json').write_text(json.dumps(verified,indent=2))

def test_scores(ids,p,known):
    cache=OUT/'scores.npz'
    if not cache.exists():
        feat=load(OUT/'neutral.npz',ids)['x']
        def read(key):
            z=load(OUT/f'logit_{key}.npz',ids)
            assert np.array_equal(z['p'],p)
            return z['x']
        one,two,mutual=[read(k) for k in ('alignment','phrase','reciprocal')]
        ker=sum(load(OUT/f'kernel{k}.npz',ids)['x'] for k in range(4))
        task=load(OUT/'task.npz',ids)['vec']
        docs=[np.load(C/f'{field}_encoded.npz')['vec'] for field in ('title','body')]
        queries=(normalize(task.mean(1)),load(OUT/'bert.npz',ids)['vec'].astype('f'))
        costs=[dict(np.load(REVERSE/f'channel{k}.npz')) for k in range(2)]
        pop=np.load(ROOT/'v479_population/structural.npz')['signals']
        mean=np.zeros(p.shape,'d')
        folds=np.zeros((5,*p.shape),'f')
        for i in range(0,len(p),48):
            sl=slice(i,i+48);h=p[sl]
            x=context(feat[sl],np.dstack([one[sl],two[sl],10*ker[sl]]))
            dense=[]
            for d in docs:
                r=np.einsum('bij,bkj->bik',d[h],task[sl])
                dense.extend([r.mean(2),r.max(2),r.min(2)])
            bundle=np.dstack([x,np.stack(dense,2)*5,mutual[sl]])
            contrasts=[]
            for query,a,temp in zip(queries,costs,TEMP):
                r=np.einsum('ij,ikj->ik',query[sl],a['docs'][h])/temp-a['norm'][h]
                contrasts.append(r-r.mean(1,keepdims=True))
            joint=np.dstack([*contrasts,np.minimum(*contrasts),pop[h]*(~known[h])[:,:,None]])
            mean[sl],folds[:,sl]=calibrated(h,known,bundle,joint)
        assert np.isfinite(mean).all() and np.isfinite(folds).all()
        save(cache,qids=ids,p=p,mean=mean,folds=folds)
    z=load(cache,ids)
    assert np.array_equal(p,z['p'])
    return z['mean'],z['folds']

def run():
    ids,cat,known,a,cfg=anchor()
    checked=json.loads((OUT/'verified.json').read_bytes())
    m=load(PANELS/'panels.npz',ids)
    p=m['p']
    mean,folds=test_scores(ids,p,known)
    s,delta=posterior(p,m['score'],m['price'],mean)
    f=load(OUT/'frontier.npz',ids)
    h=load(OUT/'heads.npz',ids)
    pred=[]
    for i in range(0,len(p),384):
        sl=slice(i,i+384)
        heads=tuple(h[k][sl] for k in ('items','x','y'))
        pred.append(predict(a[sl],heads,select(f,sl),known,p[sl],s[sl],delta[sl],folds[:,sl]))
    y=np.vstack(pred)
    assert (y!=a).any()
    save(OUT/'predictions.npz',qids=ids,final=y)
    export(KEY,a,cfg,ids,cat,y,checked,ledger=LOG,
           compliance='Frozen v401 with provenance-checked E5 v1 plus pinned BERT and local models. No E5 v2 or Qwen added. Local export only.')

if __name__=='__main__':
    with threadpool_limits(2):
        if '--verify' in sys.argv:verify()
        elif '--prepare' in sys.argv:prepare()
        else:run()

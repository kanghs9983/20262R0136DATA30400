"""Common frozen OOF development control. Fits separate candidate slopes by reference status."""
import numpy as np, json, subprocess,time
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from consent_fusion import features,fit,VIEWS,N,DEV,G,ROOT,LOCAL,EX,estimate,sort,ranks,difference,DEST
from audit_local_index import log_errors
from retrieval_audit import update_experiments,describe
from v401_benchmark import OUT,record,champion
from outside_pressure import clear
from audit_rank_disagreement import paired

def pools(dev,v):
    p=np.load(EX/('panel_'+('dev_' if dev else 'held_')+v+'.npz'))['pool']
    ref=np.load(EX/f'dev_{v}.npz')['known'] if dev else np.load(LOCAL/'witness.npz')[v+'_reference']
    return p,ref[p],N+(0 if dev else DEV)+np.arange(len(p))

def control():
    path=OUT/'control.npz'
    if path.exists():return dict(np.load(path))
    p,f,e,x=[np.vstack(z) for z in zip(*[features(True,v) for v in VIEWS])]
    a=np.load(EX/'weights.npz')
    c=np.load(ROOT/'v361_policy/conditional.npz')
    z=fit()
    g=np.tile(G[N:N+DEV],2)
    fold=a['fold']
    assert np.array_equal(fold[:DEV],fold[DEV:])
    old=np.zeros(p.shape,'f')
    bases=[]
    for j in range(5):
        h=fold==j
        assert not np.intersect1d(g[h],g[~h]).size
        s=f@a['fold_weights'][j]+e@c['weights'][j]+x@z['folds'][j]
        old[h]=s[h];bases.append(s)
    assert np.array_equal(sort(p,old),z['pred'])
    np.savez(path,p=p,old=old,bases=bases,fold=fold,full=f@a['beta']+e@c['theta']+x@z['w'])
    return dict(np.load(path))

def extract(fn,dev,v):
    p,k,q=pools(dev,v)
    a=fn(p,q,k,v,dev)
    assert a.shape[:2]==p.shape and np.isfinite(a).all()
    return np.concatenate([a*flag[:,:,None] for flag in [~k,k]],2).astype('f')

def bundle_control():
    """Replay the v435 calibration weights once, never refit them on held rows."""
    dest=OUT/'control435.npz'
    if dest.exists():return dict(np.load(dest))
    from context_mixture import Bundle
    fn=Bundle()
    z=control()
    a=np.load(OUT/'v435_bundle.npz')
    ext=np.vstack([extract(fn,True,v) for v in VIEWS])
    for k,w in enumerate(a['folds']):
        h=z['fold']==k
        z['bases'][k]+=ext@w
        z['old'][h]=z['bases'][k,h]
    z['full']+=ext@a['beta']
    assert np.array_equal(z['old'],a['score'])
    assert np.array_equal(sort(z['p'],z['old']),a['rank'])
    np.savez(dest,**z)
    return z

def evaluate(key,fn,cmd,method,train=0.,peak=None,extra=None,bundle=False):
    dst=OUT/(key+'.json')
    if dst.exists():return json.loads(dst.read_text())
    t=time.perf_counter()
    z=bundle_control() if bundle else control()
    p=z['p'];old=z['old']
    assert np.array_equal(p,np.vstack([pools(True,v)[0] for v in VIEWS]))
    ext=np.vstack([extract(fn,True,v) for v in VIEWS])
    g=G[N:N+DEV];yy=p==np.tile(g,2)[:,None]
    pre=time.perf_counter()-t
    t=time.perf_counter()
    new=old.copy();coefs=[]
    for j,b in enumerate(z['bases']):
        h=z['fold']==j
        beta=estimate(b[~h],ext[~h],yy[~h])
        coefs.append(beta);new[h]=b[h]+ext[h]@beta
    beta=estimate(z['full'],ext,yy)
    lp=lambda s:np.where(yy.any(1),(s*yy).sum(1)-logsumexp(s,1),np.nan)
    gain=lp(new)-lp(old)
    rnew=sort(p,new);rold=sort(p,old)
    np.savez(OUT/(key+'.npz'),rank=rnew,base=rold,beta=beta,folds=coefs,gain=gain,score=new)
    train+=time.perf_counter()-t
    git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    ids=np.load(LOCAL/'layout.npz')['qids'][N:N+DEV]
    err=[];rows=[];stats={};ds=[]
    for i,v in enumerate(VIEWS):
        sl=slice(i*DEV,(i+1)*DEV)
        b,r=[ranks(h[sl],g) for h in (rold,rnew)]
        known=np.load(EX/f'dev_{v}.npz')['known'][g]
        d=(r<=10).astype(int)-(b<=10);ds.append(d)
        stats[v]=dict(change=difference(r,b),log_gain=float(np.nanmean(gain[sl])),
            absent=difference(r[~known],b[~known]),known=difference(r[known],b[known]),
            from11to50=int(((b>10)&(b<=50)&(r<=10)).sum()),
            fold_net=np.bincount(z['fold'][sl],weights=d).astype(int).tolist())
        part='development_'+v
        row=describe(key,r,300,b,part,method,cmd,pre)
        row.update(git_commit=git,train_seconds=train,gpu_peak_mib=peak,validation_queries=DEV,
            baseline_version='v435_bundle_dev' if bundle else 'v392_language_dev',baseline_r10=float((b<=10).mean()))
        rows.append(row);err.append((part,ids,b,r))
    transfer=all(s['change']['net']>0 and s['log_gain']>0 for s in stats.values())
    info=dict(rows=rows,stats=stats,transfer=transfer,beta=beta.tolist(),paired_sum_ci=paired(sum(ds)),extra=extra)
    update_experiments(rows);log_errors(key,err)
    note=key+(' vs v435 OOF ' if bundle else ' vs v392 OOF ')+', '.join(f"{r['partition']} {r['r10']:.5f} +{r['new_hits']}/-{r['lost_hits']}" for r in rows)+f'. Positive gain gate {transfer}. '+method
    with open('EXPERIMENT_STATE.md','a',encoding='utf8') as f:f.write('\n'+note+'\n')
    dst.write_text(json.dumps(info,indent=2))
    print(note,'mean log gains',[round(s['log_gain'],5) for s in stats.values()],flush=True)
    return info

def historical(key,fn,devkey,cmd,method):
    if (OUT/(key+'.json')).exists():return
    report=json.loads((OUT/(devkey+'.json')).read_text())
    assert report['transfer']
    t=time.perf_counter()
    ids,g,anchor,_=champion()
    w=np.load(DEST/'market_params.npz')['w']
    rank={};details={}
    for v in VIEWS:
        p,k,q=pools(False,v)
        m=np.load(DEST/('pressure_'+v+'.npz'))
        assert np.array_equal(p,m['p'])
        base=sort(p,m['score']*w[0]-m['price'])
        assert np.array_equal(base,np.load(ROOT/'v379_comparisons/v394_competition.npz')[v])
        new=m['score']+extract(fn,False,v)@np.array(report['beta'])
        price,_=clear(p,new,w)
        s=new*w[0]-w[1]-price
        rank[v]=sort(p,s)
        np.savez(OUT/f'{key}_{v}.npz',p=p,s=s,delta=new-m['score'],price=price)
        b,r,a=[ranks(h,g) for h in [base,rank[v],anchor[v]]]
        details[v]=dict(vs394=difference(r,b),new_over_both=int(((r<=10)&(b>10)&(a>10)).sum()))
    record(key,rank,cmd,method,dict(seconds=time.perf_counter()-t,scope='cached v394 and incremental evidence',
        train=report['rows'][0]['train_seconds'],peak=report['rows'][0].get('gpu_peak_mib')),details)
    print(details,flush=True)

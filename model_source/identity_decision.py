"""One locked 800-product replay. No reads of v649 outcomes or prior 4k decisions."""
import json,time,subprocess
import numpy as np
from scipy.special import softmax,logsumexp
from threadpoolctl import threadpool_limits
from identity_control import D,N,SEED,data,estimate,save,sha,VIEWS
from identity_probe import contrast,ci,evaluate,design

def slate(p,k,base,z):
    order=np.argsort(-base,axis=1,kind='stable')
    cold=np.argsort(-np.where(k,-np.inf,z),axis=1,kind='stable')
    out=order.copy()
    slots=~np.take_along_axis(k,order,1)
    out[slots]=cold[np.arange(p.shape[1])<slots.sum(1)[:,None]]
    assert np.array_equal(np.take_along_axis(k,out,1),~slots)
    assert (np.diff(np.sort(out,axis=1),axis=1)==1).all()
    assert np.array_equal(order[~slots],out[~slots])
    return out

def model(x,k,b,y,fit):
    rows=fit&(y&~k).any(1)
    return estimate(x[rows],np.where(k[rows],-1.e6,b[rows]),y[rows],24)

def run():
    report=json.loads((D/'probe.json').read_bytes())
    assert all(x['advance'] for x in report['models'].values())
    for j in range(4):assert sha(D/f'test{j}.npz')==report['frozen'][str(j)]
    f=np.load(D/'anchor.npz')
    assert sha(D/'anchor.npz')==json.loads((D/'sources.json').read_bytes())['frozen']['anchor']
    g=data()[0][f['rows']]
    p,k,fold,prior=[f[n] for n in ('p','k','fold','s')]
    y=p==g[:,None]
    x,roles,placebo,within,permuted=design(np.load(D/'facts4.npz')['x'],f['sub'])
    arms={'roles':roles,'role_null':placebo,'within':within,'within_null':permuted}
    # No joint model until the individual claims actually pass a transfer test.
    name=['common','literal',*arms]
    dst=D/'locked.npz'
    if not dst.exists():
        t=time.perf_counter()
        res=np.full((len(name),*p.shape),np.nan)
        for j,b in enumerate(prior):
            fit=fold!=j
            assert not np.intersect1d(g[fit],g[~fit]).size
            a=b+x@model(x,k,b,y,fit)
            res[0,~fit]=b[~fit]
            res[1,~fit]=a[~fit]
            for num,z in enumerate(arms.values(),2):
                w=model(z,k,a,y,fit)
                res[num,~fit]=a[~fit]+z[~fit]@w
        assert np.isfinite(res).all()
        order=np.stack([slate(p,k,res[0],z) for z in res])
        save('locked',name=name,order=order,z=res,seconds=time.perf_counter()-t)
    return p,g,k,fold,np.load(dst)

def summaries(p,g,k,frozen):
    order,z=frozen['order'],frozen['z']
    rows=np.arange(len(p))
    hit=p==g[:,None]
    cold=(hit&~k).any(1)
    out={}
    allstats={}
    tags=list(frozen['name'])
    controls=[(1,0),(2,1),(3,1),(2,3),(4,1),(5,1),(4,5),(2,0),(4,0)]
    for v,sl in zip(VIEWS,np.split(rows,2)):
        y=g[sl]
        out[v]=dict(oracle=int(hit[sl].sum()),hits={},stats={})
        vals=[]
        for name,j in zip(tags,order):
            rank=np.take_along_axis(p[sl],j[sl],axis=1)
            r=(rank==y[:,None]).argmax(1)+1
            r[~hit[sl].any(1)]=301
            vals.append((r,rank[:,:10]))
            out[v]['hits'][name]=int((r<=10).sum())
        print(v,out[v]['hits'])
        for a,b in controls:
            tag=tags[a]+'_vs_'+tags[b]
            r,s=vals[a][0],vals[b][0]
            delta=(r<=10).astype(int)-(s<=10)
            assert not (delta[~cold[sl]]!=0).any()
            d=contrast(vals[a],vals[b])
            d['net_per_edit']=d['net']/max(1,d['edits'])
            d['reference_net']=int(delta[~cold[sl]].sum())
            d['cold_net']=int(delta[cold[sl]].sum())
            d['old_bins']={}
            for l,u in [(1,10),(11,20),(21,50),(51,100),(101,300)]:
                m=(s>=l)&(s<=u)&cold[sl]
                d['old_bins'][str(u)]=[int(m.sum()),int((delta[m]==1).sum()),int((delta[m]==-1).sum())]
            take=sl[cold[sl]]
            def logp(j):
                zz=np.where(k[take],-np.inf,z[j,take])
                return zz[hit[take]]-logsumexp(zz,axis=1)
            d['mean_log_gain']=float((logp(a)-logp(b)).mean())
            weights=softmax(np.where(k[sl],-np.inf,z[a,sl]),axis=1)
            def utility(idx):
                return np.take_along_axis(weights,order[idx,sl,:10],axis=1).sum()
            d['expected_gain_if_cold']=float(utility(a)-utility(b))
            out[v]['stats'][tag]=d
            allstats.setdefault(tag,[]).append(delta)
        print(v,[(t,r['new'],r['lost'],round(r['mean_log_gain'],4)) for t,r in out[v]['stats'].items()
                  if t in ('within_vs_literal','roles_vs_literal','within_vs_within_null','roles_vs_role_null')])
    out['paired']={}
    for tag,vectors in allstats.items():
        d=np.mean(vectors,axis=0)
        iv=ci(d)
        out['paired'][tag]=dict(mean=float(d.sum()),ci=iv,
                                  scaled_to_4000_if_exchangeable=[5*float(x) for x in iv])
    for arm,ctrl in [('roles','role_null'),('within','within_null')]:
        keys=[arm+'_vs_'+t for t in ['literal',ctrl,'common']]
        ok=all(out[v]['stats'][t]['net']>=4 and out[v]['stats'][t]['mean_log_gain']>0
               for v in VIEWS for t in keys)
        out[arm+'_advance']=ok and out['paired'][keys[0]]['ci'][0]>0
    out['commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    out['sha']=sha(D/'locked.npz')
    out['seconds']=float(frozen['seconds'])
    (D/'decision.json').write_text(json.dumps(out,indent=2),encoding='utf8')

if __name__=='__main__' and not (D/'decision.json').exists():
    with threadpool_limits(3):
        p,g,k,fold,frozen=run()
        summaries(p,g,k,frozen)

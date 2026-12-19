"""One training-only transport test. Subtract the same retrained null
before applying the joint likelihood ratio to the preserved combined prior.
No blend coefficient. Keep the same reference slots and all 300 candidates."""
from pathlib import Path
import sys
import time
import numpy as np
from filelock import FileLock
from scipy.special import logsumexp
from support_result import (REPORT,read,record,sha,design,ROUTES,V,slate,D,NAMES,
        choose,contrast,rank,describe,update_experiments,log_errors,digest,R,TARGET,
        dest,BASE,ANCHOR,threadpool_limits,CMD)
from support_fit import commit,save

FILE=D/'transport.npz'
SUMMARY=D/'transport.json'
POLICIES=['combined','transport_null','transport_joint']
def freeze(verify):
    t=time.perf_counter()
    source=read(REPORT)
    pred={};inputs=[]
    for n in ROUTES:
        a=np.load(dest(n))
        inputs.append(sha(dest(n)))
        assert inputs[-1]==source[n]['sha'] and a['names'].tolist()==NAMES
        v=a['values'].astype(float)
        block=np.load(slate(n))
        p,k=block['p'],block['k']
        assert np.array_equal(block['q'],a['q'])
        old=a['pred'][0];seats=a['active']
        # Null and actual share the same fitted reference distribution.
        # Log normalizers are constant over cold products in a request.
        z=np.stack([v[0],v[0]+(v[3]-v[2]),v[0]+(v[4]-v[2])])
        assert (z[:,k]==v[0,k]).all()
        top=np.stack([choose(p,k,row,old,seats) for row in z])
        assert np.array_equal(old,top[0]) and (top[:,seats]==old[seats]).all()
        pred[n]=top
    if FILE.exists():
        z=np.load(FILE)
        assert z['sources'].tolist()==inputs
        for n in ROUTES:assert np.array_equal(z[n],pred[n])
    else:
        assert not verify
        save(FILE,**pred,sources=inputs,commit=commit(),seconds=time.perf_counter()-t)

def run(verify):
    freeze(verify)
    for tag in ('v401_overlap','v649_protected_origin'):
        a=read(Path('releases',tag,'submission_check.json'))
        assert digest(a['submission'])==a['sha256']['submission']
    a=np.load(FILE)
    g,_,tr,b,_=design()
    extra=np.load(TARGET)['proposed']
    ids=np.load(R/'v257_local_index/layout.npz')['qids']
    info={};logs={};rows=[]
    for n,anc in zip(ROUTES,(ANCHOR,BASE)):
        data=np.load(slate(n))
        q,p,k=[data[w] for w in ('q','p','k')]
        assert np.array_equal(q,np.tile(tr,2))
        top=a[n]
        base=np.load(dest(n))
        s=base['values'].astype(float)
        r=np.stack([rank(g[q],x) for x in top])
        depth=rank(g[q],np.take_along_axis(p,np.load(anc)['orders'][-1],axis=1))
        hit=(r<=10).astype(int)
        target=(p==g[q,None])
        eligible=target.any(1)|(extra==g[q,None]).any(1)
        cold=(target&~k).any(1)
        assert (hit[:,~cold]==hit[0,~cold]).all()
        route={}
        for v,ix in zip(V,np.split(np.arange(len(q)),2)):
            tab={}
            t=ix[cold[ix]]
            for j,tag in enumerate(POLICIES):
                change=contrast((r[j,ix],top[j,ix]),(r[0,ix],top[0,ix]))
                d=hit[j,ix]-hit[0,ix]
                value=np.where(k[t],-np.inf,s[0,t]+(s[2+j,t]-s[2,t]))
                change.update(nll=float((logsumexp(value,1)-value[target[t]]).mean()),
                       gained_mid=int(((d>0)&(depth[ix]>20)&(depth[ix]<=50)).sum()),
                       lost6=int(((d<0)&(r[0,ix]>=6)).sum()),
                       folds=[int(d[b[q[ix]]==i].sum()) for i in range(4)],
                       net_per_slot=change['net']/max(1,change['edits']))
                tab[tag]=change
                key='support_odds_'+n+'_'+tag
                row=describe(key,r[j,ix],10,r[0,ix],v,'training OOF from locked support graph',CMD+
                     ' && python support_transport.py',float(a['seconds']),candidate_hit=eligible[ix])
                row.update(git_commit=str(a['commit']),changed_queries=change['changes'],
                           validation_queries=len(ix),baseline_version='support_odds_'+n+'_combined',
                           inference_seconds=float(a['seconds']))
                rows.append(row)
                logs.setdefault(key,[]).append((v,ids[q[ix]],r[0,ix],r[j,ix]))
            print(n,v,[(x['new'],x['lost'],x['net'],x['gained_mid'],round(x['nll'],5))
                      for x in tab.values()],flush=True)
            route[v]=tab
        from identity_probe import ci
        route['ci']=[ci((hit[-1]-alt).reshape(2,-1).mean(0)) for alt in hit[:-1]]
        info[n]=route
    info['sha']=sha(FILE)
    info['advance']=all(min(t[0] for t in info[n]['ci'])>0 and all(
        info[n][v]['transport_joint']['net']>=20 and info[n][v]['transport_joint']['gained_mid']>=5 and
        info[n][v]['transport_joint']['nll']<min(info[n][v][k]['nll'] for k in POLICIES[:-1])
        for v in V) for n in ROUTES)
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if SUMMARY.exists():assert read(SUMMARY)==info
        else:
            assert not verify
            update_experiments(rows)
            for key,l in logs.items():log_errors(key,l)
            record(SUMMARY,info)
    print('advance',info['advance'])
if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

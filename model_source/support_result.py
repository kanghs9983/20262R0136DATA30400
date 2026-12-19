"""Paired comparisons at the original strong training-only cutoff.
No score interpolation, cutoffs, or post-hoc route selection."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from filelock import FileLock
from duel_relay_result import (R,V,ROUTES,slate,design,sha,read,rank,ci,record,
    describe,update_experiments,log_errors,digest,source,TARGET,contrast,BASE,ANCHOR)
from support_route import (D,dest,proof,NAMES,ARMS,checked,threadpool_limits,choose,reference)
from support_incidence import LINK

CMD='python support_incidence.py && python support_fit.py && python support_route.py && python support_result.py'
REPORT=D/'comparison.json'
def evaluate(verify,*,dest=dest,proof=proof,names=NAMES,arms=ARMS,check=checked,
             cache=LINK,output=REPORT,command=CMD,prefix='support_graph_'):
    assert names[:2]==['combined','duel'] and len(arms)==2
    primary=names[-1]
    for tag in ('v401_overlap','v649_protected_origin'):
        a=read(Path('releases',tag,'submission_check.json'))
        assert digest(a['submission'])==a['sha256']['submission']
    assert all(dest(n).exists() for n in ROUTES)
    g,_,tr,b,h=design()
    ids=np.load(R/'v257_local_index/layout.npz')['qids']
    extra=np.load(TARGET)['proposed']
    logs={};rows=[];state={};changes=[]
    # A frozen intervention reuses every checkpoint. Only new work is timed.
    costs=[] if check is None else [check(i,arm) for i in range(4) for arm in arms]
    fit=sum(float(r['fit']) for r in costs)
    prep=sum(float(r['prepare']) for r in costs[::2])+float(np.load(cache)['seconds'])
    peak=max((float(r['peak']) for r in costs),default=0.)
    for n,file in zip(ROUTES,(ANCHOR,BASE)):
        z=np.load(dest(n))
        assert z['names'].tolist()==names and z['proof'].tolist()==proof(n)
        top=z['pred'];active=z['active'];val=z['values']
        data=np.load(slate(n))
        q,p,k=[data[s] for s in ('q','p','k')]
        assert np.array_equal(q,np.tile(tr,2)) and np.array_equal(z['q'],q)
        assert np.array_equal(top[:2],np.load(reference(n))['pred'][[0,-1]])
        assert all(np.array_equal(choose(p,k,s,top[0],active),a) for s,a in zip(val,top))
        assert (top[:,active]==top[0,active]).all()
        truth=p==g[q,None]
        cold=(truth&~k).any(1)
        reachable=truth.any(1)|(g[q,None]==extra).any(1)
        original=rank(g[q],np.take_along_axis(p,np.load(file)['orders'][-1],axis=1))
        r=np.stack([rank(g[q],a) for a in top])
        hit=(r<=10).astype(int)
        assert (hit[:,~cold]==hit[0,~cold]).all()
        changes.append(hit[-1]-hit[0])
        detail={'sha':sha(dest(n))}
        for v,ix in zip(V,np.split(np.arange(len(q)),2)):
            for j in range(8):
                u=ix[h[q[ix]]==j]
                bank=g[np.load(source(v,j))['bank']]
                assert np.array_equal(np.isin(top[0,u],bank),active[u])
                assert (np.isin(top[:,u],bank)==active[u]).all()
            t=ix[cold[ix]]
            info={}
            for j,label in enumerate(names):
                stats=contrast((r[j,ix],top[j,ix]),(r[0,ix],top[0,ix]))
                d=hit[j,ix]-hit[0,ix]
                u=np.where(k[t],-np.inf,val[j,t]).astype(float)
                stats.update(nll=float((logsumexp(u,1)-u[truth[t]]).mean()),
                     folds=[int(d[b[q[ix]]==i].sum()) for i in range(4)],
                     recovered=np.histogram(original[ix][d>0],[1,11,21,51,101,301])[0].tolist(),
                     lost6_10=int(((d<0)&(r[0,ix]>=6)).sum()),
                     net_per_swap=stats['net']/max(stats['edits'],1))
                info[label]=stats
                key=prefix+n+'_'+label
                row=describe(key,r[j,ix],10,r[0,ix],v,'training OOF, paired support',command,
                     prep+fit+float(z['seconds']),candidate_hit=reachable[ix])
                row.update(git_commit=str(z['commit']),changed_queries=stats['changes'],
                     validation_queries=len(ix),gpu_peak_allocated_mib=max(peak,float(z['peak'])),
                     train_seconds=fit,inference_seconds=float(z['seconds']),
                     baseline_version=prefix+n+'_combined')
                rows.append(row)
                logs.setdefault(key,[]).append((v,ids[q[ix]],r[0,ix],r[j,ix]))
            info['vs']={tag:contrast((r[-1,ix],top[-1,ix]),(r[j,ix],top[j,ix]))
                        for j,tag in enumerate(names[1:-1],1)}
            print(n,v,[(m['new'],m['lost'],m['net'],m['recovered'][2],round(m['nll'],5))
                      for m in (info[t] for t in names)],flush=True)
            detail[v]=info
        detail['paired_vs']={s:ci((hit[-1]-o).reshape(2,-1).mean(0)) for s,o in zip(names[:-1],hit[:-1])}
        print(n,detail['paired_vs'],flush=True)
        state[n]=detail
    for label,sign in [('win',1),('loss',-1)]:
        state[label]=((changes[0]==sign)&(changes[1]==sign)).reshape(2,-1).sum(1).tolist()
    state['advance']=all(min(a[0] for a in state[n]['paired_vs'].values())>0 and
        all(state[n][v][primary]['net']>=20 and state[n][v][primary]['recovered'][2]>=5 and
            state[n][v][primary]['nll']<min(state[n][v][c]['nll'] for c in names[:-1]) for v in V)
        for n in ROUTES)
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if output.exists():assert read(output)==state
        else:
            assert not verify
            update_experiments(rows)
            for key,log in logs.items():log_errors(key,log)
            record(output,state)
    print('shared gains/losses',state['win'],state['loss'],'advance',state['advance'])
if __name__=='__main__':
    with threadpool_limits(2):evaluate('--verify' in sys.argv)

"""Compare locked panels and quantify losses on the complete slate.
Inspect shared failures after all predictions are frozen, never during fit."""
import sys,time
from pathlib import Path
import numpy as np
from filelock import FileLock
from scipy.special import logsumexp
from token_reader import (D,ROUTES,ARMS,file,weight,ranks,design,panel,sha,
    save,threadpool_limits,commit)
import origin_decide as parent
from support_result import (R,V,read,record,choose,rank,contrast,digest,ci,TARGET,
    slate,describe,update_experiments,log_errors)
from verify_marginal import ledger

CMD='python token_links.py && python token_reader.py && python name_test.py'
def lock(n,verify,*,weight=weight,ranks=ranks,labels=ARMS,directory=D):
    z=np.load(ranks(n))
    assert z['proof'].tolist()==[sha(file(n))]+[sha(weight(i)) for i in range(4)]
    g,f,tr,b,_=design()
    for i in range(4):
        t=np.load(weight(i))
        assert np.array_equal(t['train'],np.load(file(i))['q'])
        assert not np.intersect1d(g[t['train']],g[tr[b[tr]==i]]).size
    assert z['labels'].tolist()==labels
    q,p,k,s,_=panel(n)
    assert np.array_equal(q,np.tile(tr,2)) and np.array_equal(q,z['q'])
    a=np.load(parent.dest(n))
    ref,active=a['pred'][0],a['active']
    start=time.perf_counter()
    vals=np.concatenate([s[None],s[None]+z['change']])
    out=np.stack([choose(p,k,u,ref,active) for u in vals])
    assert np.array_equal(out[0],ref) and (out[:,active]==ref[active]).all()
    assert (vals[:,k]==s[k]).all() and np.isfinite(vals).all()
    dst=directory/f'locked_{n}.npz'
    if dst.exists():
        old=np.load(dst)
        assert old['source']==sha(ranks(n)) and np.array_equal(out,old['pred'])
    else:
        assert not verify
        save(dst,q=q,pred=out,seconds=time.perf_counter()-start,source=sha(ranks(n)),commit=commit())
    return dst,vals

def evaluate(verify,arms,cache,labels,command,prefix,report,*,fold=None,extra_reachable=None):
    for tag in ('v401_overlap','v649_protected_origin'):
        a=read(Path('releases',tag,'submission_check.json'))
        assert digest(a['submission'])==a['sha256']['submission']
    g,_,tr,b,_=design()
    q=np.tile(tr,2)
    subset=slice(None) if fold is None else b[q]==fold
    q=q[subset]
    assert len(q)>0
    stage='fit-only four product folds' if fold is None else f'fit-only pilot fold {fold}'
    ids=np.load(R/'v257_local_index/layout.npz')['qids'][q]
    y=g[q]
    assert np.array_equal(*np.split(ids,2)) and not np.isin(y,np.load(R/'v257_local_index/layout.npz')['gold'][-4800:]).any()
    added=(y[:,None]==np.load(TARGET)['proposed'][subset]).any(1)
    if extra_reachable is not None:
        added|=(extra_reachable[subset]==y[:,None]).any(1)
    rows=[];logs={};expect={};state={}
    both=np.ones(len(q),bool)
    info={}
    for n in ROUTES:
        dst,vals=arms[n]
        z=np.load(dst)
        data=np.load(slate(n))
        p,k=data['p'][subset],data['k'][subset]
        assert np.array_equal(q,data['q'][subset]) and np.array_equal(q,z['q'])
        truth=p==y[:,None]
        eligible=truth.any(1)|added
        cold=(truth&~k).any(1)
        r=np.stack([rank(y,t) for t in z['pred']])
        hits=(r<=10).astype(int)
        assert not hits[:,~eligible].any() and (hits[:,~cold]==hits[0,~cold]).all()
        scores=np.where(k[None],-np.inf,vals)
        orig=1+(scores[0]>scores[0][np.arange(len(y)),truth.argmax(1),None]).sum(1)
        both&=cold&(hits[0]==0)&(orig>=11)&(orig<=50)
        info[n]=(hits,orig)
        data={'sha':sha(dst)}
        top=z['pred']
        train,test,peak=cache[n]
        for view,t in zip(V,np.split(np.arange(len(q)),2)):
            u=t[cold[t]]
            out={}
            for j,tag in enumerate(labels):
                pair=contrast((r[j,t],top[j,t]),(r[0,t],top[0,t]))
                d=hits[j,t]-hits[0,t]
                x=scores[j,u].astype('d')
                pair.update(nll=float((logsumexp(x,1)-x[truth[u]]).mean()),
                    cold_wins=np.histogram(orig[t][d>0],[1,11,21,51,101,301])[0].tolist(),
                    folds=[int(d[b[q[t]]==i].sum()) for i in range(4)],lost_early=int(((d<0)&(r[0,t]<=5)).sum()))
                out[tag]=pair
                key=prefix+n+'_'+tag
                row=describe(key,r[j,t],10,r[0,t],view,stage,command,train+test,candidate_hit=eligible[t])
                row.update(git_commit=str(z['commit']),validation_queries=len(t),changed_queries=pair['changes'],
                    train_seconds=train,inference_seconds=test,gpu_peak_allocated_mib=peak,baseline_version=prefix+n+'_'+labels[0])
                rows.append(row)
                logs.setdefault(key,[]).append((view,ids[t],r[0,t],r[j,t]))
                expect[key,view]=hits[0,t],hits[j,t],ids[t]
            data[view]=out
            print(n,view,[(x['new'],x['lost'],x['net'],x['cold_wins'][2],round(x['nll'],5)) for x in out.values()],flush=True)
        data['paired']={name:ci((hits[-1]-h).reshape(2,-1).mean(0)) for h,name in zip(hits[:-1],labels[:-1])}
        state[n]=data
    overlap=both.copy()
    state['common_11_50']=both.reshape(2,-1).sum(1).tolist()
    for n,(hits,orig) in info.items():
        overlap&=hits[-1].astype(bool)
        state[n]['recovered_shared']=(hits*both).reshape(len(labels),2,-1).sum(2).tolist()
    state['common_recovery']=overlap.reshape(2,-1).sum(1).tolist()
    print('shared 11-50, recovered on both',state['common_11_50'],state['common_recovery'])
    state['promising']=all(min(c[0] for c in state[n]['paired'].values())>0 and
        all(state[n][v][labels[-1]]['net']>=20 and state[n][v][labels[-1]]['nll']<state[n][v][labels[0]]['nll']
        for v in V) for n in ROUTES)
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if report.exists():assert read(report)==state
        else:
            assert not verify
            update_experiments(rows)
            for key,log in logs.items():log_errors(key,log)
            record(report,state)
    if verify:ledger(expect,(prefix.encode(),))

def run(verify):
    results={n:lock(n,verify) for n in ROUTES}
    fits=[np.load(weight(i)) for i in range(4)]
    train=sum(float(z['seconds']) for z in fits)
    cost={}
    for n in ROUTES:
        a=np.load(ranks(n))
        t=float(a['seconds'])+float(np.load(results[n][0])['seconds'])
        cost[n]=(train,t,max(float(z['peak']) for z in fits+[a]))
    evaluate(verify,results,cost,['combined',*ARMS],CMD,'name_role_',D/'result.json')
if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

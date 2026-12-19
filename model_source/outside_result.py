"""Evaluate source-level probability transfer only after freezing all choices."""
import time,sys
import numpy as np
from pathlib import Path
from filelock import FileLock
from outside_packet import (JOINT,PRIOR,base,read,slate,proof,JOIN,SEND,REPLY,DEST,REPORT,V,
                           NAMES,place,save,design,commit,sha,threadpool_limits)
from support_result import R,rank,ci,TARGET,record,digest,contrast,describe,update_experiments,log_errors
from verify_marginal import ledger

ARMS=['joint','conditional','all']
CMD='python outside_packet.py; Colab outside_t4.py; python outside_result.py'

def freeze(verify,*,join=JOIN,send=SEND,reply=REPLY,dest=DEST,extra=()):
    t=time.perf_counter()
    a=np.load(join)
    assert a['proof'].tolist()==proof()+list(extra) and sha(JOINT)==read(PRIOR)['sha']
    z=np.load(JOINT)
    q=z['q']
    np.testing.assert_array_equal(q,a['q'])
    policy=np.load(reply)
    assert policy['digest']==sha(send)==a['packet']
    v=np.load(send,allow_pickle=False)
    assert np.array_equal(np.sort(a['restore']),np.arange(len(v)))
    c=policy['counts'].astype('i')
    assert c.shape==(len(v),11)
    # Validate every budget with direct, stable, cross-source sorting.
    positions=np.argsort(-v,axis=1,kind='stable')
    scan=np.cumsum(positions[:,:10]>=10,axis=1)
    assert (c[:,0]==0).all()
    np.testing.assert_array_equal(c[:,1:],scan)
    table=c[a['restore']].reshape(2,len(a['ids']),len(q),11)
    rows=np.arange(len(q))
    pred={}
    for ni,n in enumerate(NAMES):
        count=z[n+'_count'][-1]
        warm=z[n+'_warm'][-1]
        cold=z[n+'_cold']
        active=np.load(base.dest(n))['active']
        original=z[n+'_pred'][-1]
        np.testing.assert_array_equal(original,place(warm,cold,active,count))
        allpred=[original];chosen=[]
        for j,outside in enumerate(a['ids']):
            enter=table[ni,j,rows,10-count]
            keep=10-count-enter
            modified=cold.copy()
            r,m=np.where((np.arange(10)>=keep[:,None])&(np.arange(10)<10-count[:,None]))
            modified[r,m]=outside[r,m-keep[r]]
            ans=place(warm,modified,active,count)
            assert np.array_equal((original!=ans).sum(1),enter)
            chosen.append(enter)
            allpred.append(ans)
        pred[n]=np.stack(allpred)
        pred[n+'_changes']=np.stack(chosen)
    if dest.exists():
        locked=np.load(dest)
        assert locked['src'].tolist()==[sha(join),sha(reply)]
        for k,v in pred.items():np.testing.assert_array_equal(v,locked[k])
    else:
        assert not verify
        save(dest,**pred,q=q,commit=commit(),src=[sha(join),sha(reply)],
             seconds=time.perf_counter()-t+float(a['seconds']+policy['seconds']),peak=policy['peak'])

def audit(verify):
    for name in ('v401_overlap','v649_protected_origin'):
        f=read(Path('releases',name,'submission_check.json'))
        assert digest(f['submission'])==f['sha256']['submission']
    locked=np.load(DEST)
    g,_,tr,b,h=design()
    q=locked['q']
    np.testing.assert_array_equal(q,np.tile(tr,2))
    y=g[q]
    ids=np.load(R/'v257_local_index/layout.npz')['qids'][q]
    assert not np.intersect1d(y,np.load(R/'v257_local_index/layout.npz')['gold'][-4800:]).size
    extra=np.load(JOIN)['ids']
    memory=np.load(TARGET)['proposed']
    report={};logs={};updates=[];check={}
    for n in NAMES:
        pool=np.load(slate(n))['p']
        ceiling=(pool==y[:,None]).any(1)|(memory==y[:,None]).any(1)
        top=locked[n]
        r=np.stack([rank(y,a) for a in top])
        hit=(r<=10).astype(int)
        delta=hit-hit[0]
        assert not ((delta>0)&ceiling[None]).any()
        result={}
        for v,ix in zip(V,np.split(np.arange(len(q)),2)):
            details={}
            for j,label in enumerate(ARMS):
                d=delta[j,ix]
                reachable=ceiling if j==0 else ceiling|(extra[j-1]==y[:,None]).any(1)
                assert not hit[j,~reachable].any()
                a=contrast((r[j,ix],top[j,ix]),(r[0,ix],top[0,ix]))
                count=int((top[j,ix]!=top[0,ix]).sum())
                a.update(swaps=count,net_per_swap=float(d.sum()/max(count,1)),net_by_fold=[
                    int(d[b[q[ix]]==i].sum()) for i in range(4)],new_reachable=int((reachable[ix]&~ceiling[ix]).sum()))
                details[label]=a
                key='outside_prior_'+n+'_'+label
                row=describe(key,r[j,ix],10,r[0,ix],v,'OOF cold expansion vs joint C12',CMD,
                             float(locked['seconds']),candidate_hit=reachable[ix])
                row.update(git_commit=str(locked['commit']),validation_queries=len(ix),changed_queries=a['changes'],
                        baseline_version='outside_prior_'+n+'_joint',inference_seconds=float(locked['seconds']),
                        gpu_peak_allocated_mib=float(locked['peak']))
                updates.append(row)
                logs.setdefault(key,[]).append((v,ids[ix],r[0,ix],r[j,ix]))
                check[key,v]=hit[0,ix],hit[j,ix],ids[ix]
            result[v]=details
            print(n,v,[(k,z['new'],z['lost'],z['net'],z['swaps']) for k,z in details.items()],flush=True)
        result['ci']=ci(delta[-1].reshape(2,-1).mean(0))
        result['vs_conditional']=ci((hit[-1]-hit[1]).reshape(2,-1).mean(0))
        report[n]=result
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if REPORT.exists():assert read(REPORT)==report
        else:
            assert not verify
            update_experiments(updates)
            for key,v in logs.items():log_errors(key,v)
            record(REPORT,report)
    if verify:ledger(check,(b'outside_prior_',))

if __name__=='__main__':
    verify='--verify' in sys.argv
    with threadpool_limits(2):
        freeze(verify)
        audit(verify)

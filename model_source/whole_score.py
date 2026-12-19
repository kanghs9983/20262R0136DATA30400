"""Separate warm-only retrieval, the union oracle and actual top-10 changes."""
import sys
from pathlib import Path
import numpy as np
from filelock import FileLock
from whole_choice import (D,R,LOCK,TAGS,inputs,decide,read,dest,source,
                          ARMS,V,sha,threadpool_limits)
from whole_route import FIT,design
from reader_ceiling import panels
from graph_full_eval import rank,ci,record
from retrieval_audit import describe,update_experiments
from audit_local_index import log_errors
from open_proof import digest

CMD='python whole_bank.py && python whole_route.py && python whole_choice.py && python whole_score.py'
K=[1,5,10,20,32,50,64,100,200,300]
def run(verify):
    for tag in ('v401_overlap','v649_protected_origin'):
        a=read(Path('releases',tag,'submission_check.json'))
        assert digest(a['submission'])==a['sha256']['submission']
    q,p,k,warm,g=panels()
    z=np.load(LOCK)
    assert z['inputs'].tolist()==inputs() and z['tags'].tolist()==TAGS and np.array_equal(q,z['q'])
    out={'source':sha(LOCK)}
    full=z['pred']
    rates=np.stack([rank(g,x) for x in full])
    hit=(rates<=10).astype(int)
    assert hit[0].reshape(2,-1).sum(1).tolist()==[6104,6095]
    assert (hit[:,~warm]==hit[0,~warm]).all()
    registered=design()[0]
    lookup=np.load(R/'v257_local_index/layout.npz')['qids']
    original=(p==g[:,None]).any(1)
    fit=np.load(FIT)
    info=[];logs={}
    for v,ix in zip(V,np.split(np.arange(len(q)),2)):
        times=0
        peak=float(fit['peak'])
        retrieved=np.full((3,len(ix),300),-1,'i')
        forbidden=0
        for j in range(8):
            a=np.load(dest(v,j))
            ids=a['ids']
            at=np.searchsorted(q[ix],a['q'])
            r=ix[at]
            b=registered[np.load(source(v,j))['bank']]
            assert np.isin(ids,b).all() and (np.diff(np.sort(ids,axis=2),axis=2)>0).all()
            assert np.array_equal(warm[r],np.isin(g[r],b))
            flag=np.isin(full[0,r],b)
            assert np.array_equal(full[:,r],decide(full[0,r],flag,p[r],ids))
            for arm in full[:,r]:assert np.array_equal(np.isin(arm,b),flag)
            times+=float(a['seconds'])
            peak=max(peak,float(a['peak']))
            retrieved[:,at]=ids
            forbidden+=int(a['bad'])
        assert (retrieved>=0).all()
        rr=np.stack([rank(g[ix],a) for a in retrieved])
        assert (rr[:,~warm[ix]]>300).all()
        n=int(warm[ix].sum())
        outside=~original[ix]&warm[ix]
        report={'warm':n,'miss':int(outside.sum()),'bank_seconds':times,
                'excluded_pairs':forbidden,'peak':peak}
        for h,t in enumerate(ARMS):
            a=rr[h]
            report['bank_'+t]=dict(recall=[float((a<=cut).sum()/n) for cut in K],
                 added=[int(((a<=cut)&outside).sum()) for cut in K],cuts=K,
                 union_at_300=float((original[ix]|(a<=300)).mean()))
        base=hit[0,ix]
        for h,t in enumerate(TAGS):
            delta=hit[h,ix]-base
            edits=int((np.sort(full[h,ix],1)!=np.sort(full[0,ix],1)).any(1).sum())
            report[t]=dict(hits=int(hit[h,ix].sum()),r10=float(hit[h,ix].mean()),edits=edits,
                new=int((delta>0).sum()),lost=int((delta<0).sum()),net=int(delta.sum()),
                outside=int(((delta>0)&outside).sum()),per_edit=float(delta.sum()/max(1,edits)),
                ci=ci(delta))
            key='whole_memory_'+t
            # The only expansion available to the primary external arm
            # is its first memory item. There is no complete final tail.
            can=original[ix] if not h else original[ix]|(rr[min(h-1,2)]<=(1 if h==4 else 300))
            row=describe(key,rates[h,ix],10,rates[0,ix],v,'training OOF, reference proposal diagnostic',
                         CMD,times+float(fit['seconds']+z['seconds']),candidate_hit=can)
            row.update(git_commit=str(z['commit']),validation_queries=len(ix),changed_queries=edits,
                       gpu_peak_allocated_mib=peak,baseline_version='whole_memory_deep')
            info.append(row)
            logs.setdefault(key,[]).append((v,lookup[q[ix]],rates[0,ix],rates[h,ix]))
        print(v,'warm missing',report['miss'],'added at',K,
            [report['bank_'+t]['added'] for t in ARMS],flush=True)
        print(v,'edits new lost net',[(report[t]['edits'],report[t]['new'],report[t]['lost'],
               report[t]['net']) for t in TAGS],flush=True)
        out[v]=report
    out['ci']={t:ci((hit[i]-hit[0]).reshape(2,-1).mean(0)) for i,t in enumerate(TAGS)}
    print('paired',out['ci'])
    path=D/'result.json'
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if path.exists():assert read(path)==out
        else:
            assert not verify
            update_experiments(info)
            for exp,rows in logs.items():log_errors(exp,rows)
            record(path,out)

if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

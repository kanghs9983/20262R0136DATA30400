"""Compare prelocked lists with identical cold products and seat counts."""
import sys
from pathlib import Path
import numpy as np
from filelock import FileLock
from whole_admit import TARGET,TAGS,checkpoint,cache,panels as files,proof,design,threadpool_limits
from whole_choice import D,R,LOCK,V,sha,source,read
from whole_route import FIT,dest
from reader_ceiling import panels
from whole_score import rank,ci,record,describe,update_experiments,log_errors,digest

CMD='python whole_nested.py && python whole_support.py && python whole_admit.py && python whole_audit.py'
def run(verify):
    for name in ('v401_overlap','v649_protected_origin'):
        a=read(Path('releases',name,'submission_check.json'))
        assert digest(a['submission'])==a['sha256']['submission']
    q,p,k,warm,g=panels()
    reg,_,tr,b,h=design()
    z=np.load(TARGET)
    assert z['sources'].tolist()==proof()+[sha(checkpoint(i)) for i in range(4)]
    assert z['tags'].tolist()==TAGS and np.array_equal(q,z['q'])
    a=z['pred']
    n=z['proposed']
    assert np.array_equal(a[0],np.load(LOCK)['pred'][0])
    assert (np.diff(np.sort(a,axis=2),axis=2)>0).all()
    old=(p==g[:,None]).any(1)
    extra=(n==g[:,None]).any(1)
    assert not ((old|~warm)&extra).any()
    rates=np.stack([rank(g,top) for top in a])
    hit=(rates<=10).astype(int)
    assert (hit[:,~warm]==hit[0,~warm]).all()
    assert not ((hit>hit[0])&~extra).any()
    out={'source':sha(TARGET)}
    paired=lambda d:ci(d.reshape(2,-1).mean(0))
    out['ci']={t:paired(hit[i]-hit[0]) for i,t in enumerate(TAGS)}
    out['residual_vs_catalog']=paired(hit[-1]-hit[-2])
    status=np.zeros(len(q),bool)
    info=[];logs={}
    lookup=np.load(R/'v257_local_index/layout.npz')['qids']
    fit=sum(float(np.load(checkpoint(i))['seconds']) for i in range(4))
    for v,ix in zip(V,np.split(np.arange(len(q)),2)):
        costs=[np.load(x) for x in [FIT,cache(v),*files(v),*[dest(v,j) for j in range(8)]]]
        peak=max(float(c['peak']) for c in costs)
        cost=sum(float(c['seconds']) for c in costs)+fit
        for j in range(8):
            r=ix[h[q[ix]]==j]
            bank=reg[np.load(source(v,j))['bank']]
            mask=np.isin(a[0,r],bank)
            assert np.isin(n[r],bank).all()
            status[r]=mask.any(1)
            for pred in a[:,r]:
                assert np.array_equal(np.isin(pred,bank),mask)
                assert np.array_equal(pred[~mask],a[0,r][~mask])
        out[v]=dict(oracle_added=int(extra[ix].sum()),reachable=int((extra[ix]&status[ix]).sum()))
        for m,tag in enumerate(TAGS):
            d=hit[m,ix]-hit[0,ix]
            edits=int((np.sort(a[m,ix],1)!=np.sort(a[0,ix],1)).any(1).sum())
            seats=int((~(a[m,ix,:,None]==a[0,ix,None,:]).any(2)).sum())
            metrics=dict(hits=int(hit[m,ix].sum()),r10=float(hit[m,ix].mean()),
                         edits=edits,seats=seats,new=int((d>0).sum()),lost=int((d<0).sum()),
                         net=int(d.sum()),ci=ci(d),per_edit=float(d.sum()/max(edits,1)),
                         fold_net=[int(d[b[q[ix]]==i].sum()) for i in range(4)])
            out[v][tag]=metrics
            exp='whole_admit_'+tag
            eligible=(old|extra)[ix] if m else old[ix]
            row=describe(exp,rates[m,ix],10,rates[0,ix],v,'nested training OOF only, warm admission',
                         CMD,cost,candidate_hit=eligible)
            row.update(git_commit=str(z['commit']),validation_queries=len(ix),changed_queries=edits,
                       gpu_peak_allocated_mib=peak,baseline_version='whole_admit_deep')
            info.append(row)
            logs.setdefault(exp,[]).append((v,lookup[q[ix]],rates[0,ix],rates[m,ix]))
        print(v,out[v]['oracle_added'],out[v]['reachable'],'edits/new/lost/net',
              [(t,*[out[v][t][k] for k in ['edits','new','lost','net']]) for t in TAGS],flush=True)
    print(out['ci'],out['residual_vs_catalog'],flush=True)
    out['advance']=all(out[v]['residual']['net']>=20 and
        out[v]['residual']['net']>max(out[v][t]['net'] for t in TAGS[:-1]) for v in V) and (
        out['ci']['residual'][0]>0 and out['residual_vs_catalog'][0]>0)
    dst=D/'admission.json'
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if dst.exists():assert read(dst)==out
        else:
            assert not verify
            update_experiments(info)
            for exp,rows in logs.items():log_errors(exp,rows)
            record(dst,out)

if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

"""Only compare frozen lists here. No cutoffs selected using outcomes."""
import sys
from pathlib import Path
from filelock import FileLock
import numpy as np
from support_result import (R,ROUTES,V,slate,TARGET,rank,contrast,ci,describe,read,record,
                            digest,update_experiments,log_errors,threadpool_limits,design,sha)
from tail_local import D,OUT,PACK,GPU,MAP,TAGS
from verify_marginal import ledger

CMD='python tail_export.py; T4 tail_quadrature.py on shuffled packet; python tail_local.py; python tail_result.py'
REPORT=D/'allocation.json'

def run(verify,*,OUT=OUT,PACK=PACK,GPU=GPU,TAGS=TAGS,MAP=MAP,CMD=CMD,
        REPORT=REPORT,prefix='tail_alloc_',extra=None):
    for tag in ('v401_overlap','v649_protected_origin'):
        a=read(Path('releases',tag,'submission_check.json'))
        assert digest(a['submission'])==a['sha256']['submission']
    g,_,tr,b,_=design()
    z=np.load(OUT)
    q=z['q']
    assert z['packet']==sha(PACK) and z['result']==sha(GPU)
    assert z['tags'].tolist()==TAGS and np.array_equal(q,np.tile(tr,2))
    layout=np.load(R/'v257_local_index/layout.npz')
    # design() trims the historical 4k before constructing the folds.
    assert len(layout['gold'])==len(g)+4000
    np.testing.assert_array_equal(layout['gold'][:len(g)],g)
    assert not np.intersect1d(g[q],layout['gold'][-4800:]).size
    y=g[q,None]
    t4=np.load(GPU)
    fit=float(z['fit'])
    test=float(z['apply']+t4['seconds']+np.load(MAP)['seconds'])
    ids=layout['qids'][q]
    state={'sha':sha(OUT)}
    rows=[];logs={};expect={}
    for n in ROUTES:
        s=np.load(slate(n))
        assert np.array_equal(s['q'],q)
        eligible=(s['p']==y).any(1)|(np.load(TARGET)['proposed']==y).any(1)
        if extra is not None:eligible|=(extra==y).any(1)
        top=z[n+'_pred']
        sizes=z[n+'_count']
        r=np.stack([rank(g[q],a) for a in top])
        hit=(r<=10).astype(int)
        w=z[n+'_warm']==y
        c=z[n+'_cold']==y
        assert not hit[:,~eligible].any()
        gap=np.where(w.any(-1),w.argmax(-1)+1-sizes,
              np.where(c.any(1),c.argmax(1)+1-(10-sizes),20))
        np.testing.assert_array_equal(gap<=0,hit)
        if w.ndim==3:
            assert (w.any(-1)==w[0].any(-1)).all()
            w=w[0]
        detail={}
        for view,ix in zip(V,np.split(np.arange(len(q)),2)):
            data={}
            for j,label in enumerate(TAGS):
                a=contrast((r[j,ix],top[j,ix]),(r[0,ix],top[0,ix]))
                delta=(hit[j]-hit[0])[ix]
                a.update(folds=[int(delta[b[q[ix]]==i].sum()) for i in range(4)],
                    seats=int(abs(sizes[j,ix]-sizes[0,ix]).sum()),
                    warm_net=int(delta@w[ix].any(1)),cold_net=int(delta@c[ix].any(1)),
                    one_away=int(((gap[0,ix]==1)&(delta>0)).sum()))
                if z[n+'_warm'].ndim==2:
                    assert a['changes']==int((sizes[j,ix]!=sizes[0,ix]).sum())
                key=prefix+n+'_'+label
                row=describe(key,r[j,ix],10,r[0,ix],view,'training OOF nested allocation',CMD,fit+test,candidate_hit=eligible[ix])
                row.update(git_commit=str(z['commit']),changed_queries=a['changes'],validation_queries=len(ix),
                    gpu_peak_allocated_mib=float(t4['peak']),train_seconds=fit,inference_seconds=test,
                    baseline_version=prefix+n+'_combined')
                rows.append(row)
                logs.setdefault(key,[]).append((view,ids[ix],r[0,ix],r[j,ix]))
                expect[key,view]=hit[0,ix],hit[j,ix],ids[ix]
                data[label]=a
            detail[view]=data
            print(n,view,[(a['changes'],a['new'],a['lost'],a['net'],a['warm_net']) for a in data.values()],flush=True)
        detail['paired']={t:ci((hit[-1]-hit[j]).reshape(2,-1).mean(0)) for j,t in enumerate(TAGS[:-1])}
        print(n,'paired',detail['paired'])
        state[n]=detail
    state['advance']=all(min(state[n][v][TAGS[-1]]['net'] for v in V)>0 and
        all(sum(state[n][v][TAGS[-1]]['net']-state[n][v][k]['net'] for v in V)>0
            for k in TAGS[1:-1]) for n in ROUTES)
    print('advance',state['advance'])
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if REPORT.exists():assert read(REPORT)==state
        else:
            assert not verify
            update_experiments(rows)
            for key,log in logs.items():log_errors(key,log)
            record(REPORT,state)
    if verify:ledger(expect,(prefix.encode(),))

if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

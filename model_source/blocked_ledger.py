"""Task-only matched ledger for blocked ablations and 112-member catalog rankers."""
import time,subprocess,json
import numpy as np
from exchange_benchmark import log,ranks,VIEWS,LOCAL,OUT as EX
from blocked_neighbors import OUT
from audit_local_index import difference,log_errors
from retrieval_audit import describe,update_experiments

def record(key,q,ordered,base,baseline,cmd,times,method,part,info=None):
    data=np.load(LOCAL/'layout.npz')
    g=data['gold'][q]
    assert np.array_equal(np.sort(ordered,1),np.sort(base,1))
    assert (np.diff(np.sort(ordered,1),axis=1)>0).all()
    b,r=ranks(base,g),ranks(ordered,g)
    delta=difference(r,b)
    d=dict(baseline=baseline,matched=delta,extra=info)
    print(key,part,round(float((r<=10).mean()),5),delta,flush=True)
    if part=='historical':
        assert np.array_equal(q,np.arange(len(data['gold'])-4000,len(data['gold'])))
        for v in VIEWS:
            cold=~np.load(LOCAL/'witness.npz')[v+'_reference'][g]
            d[v+'_cold']=difference(r[cold],b[cold])
        log(key,dict.fromkeys(VIEWS,ordered),cmd,method,times,d,True)
        return
    name=key+'_'+part
    receipt=OUT/(name+'.json')
    if receipt.exists():return
    row=describe(name,r,ordered.shape[1],b,part,method,cmd,times['seconds'])
    row.update(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
               train_seconds=times['train'],gpu_peak_mib=times.get('peak'),baseline_version=baseline,
               validation_queries=len(q),baseline_r10=float((b<=10).mean()))
    np.savez(OUT/(name+'.npz'),rank=ordered,q=q)
    update_experiments([row])
    log_errors(name,[(part,data['qids'][q],b,r)])
    note=f"{name} R10 {row['r10']:.5f} +{delta['new']}/-{delta['lost']} net {delta['net']:+d} vs {baseline}"
    with open('EXPERIMENT_STATE.md','a',encoding='utf8') as f:f.write('\n'+note+'\n')
    receipt.write_text(json.dumps(dict(rows=[row],stats=d,timing=times),indent=2))

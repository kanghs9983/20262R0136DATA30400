"""Product-paired ledger against the v307 user-reported best."""
import time,json,subprocess,hashlib
import numpy as np
from fusion_benchmark import DIR,LOCAL,ROOT,VIEWS,ranks,baseline
from local_postings import N,DEV

OUT=ROOT/'v310_exchange'
MIN_NET=20
CHAMP='v307_transport'
def current():
    x=baseline()
    z=np.load(DIR/'depth/v307.npz')
    old={v:z[v] for v in VIEWS}
    g=x['gold']
    assert np.array_equal(np.load(LOCAL/'layout.npz')['gold'][N+DEV:],g)
    assert [int((ranks(old[v],g)<=10).sum()) for v in VIEWS]==[3391,3362]
    return x['qids'],g,old

def log(key,pred,cmd,method,times,detail=None,standalone=False):
    from audit_local_index import difference,log_errors
    from audit_rank_disagreement import paired
    from retrieval_audit import describe,update_experiments
    OUT.mkdir(exist_ok=True)
    dst=OUT/(key+'.json')
    if dst.exists():
        print('recorded',key)
        return
    ids,g,m=current()
    split=np.load(ROOT/'v235_cold_expansion/conditional.npz')
    assert np.array_equal(split['qids'],ids)
    rows=[];errors=[];effects=[];report={}
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    for v in VIEWS:
        p=pred[v]
        assert p.shape[0]==len(ids) and p.shape[1]>=10
        assert (np.diff(np.sort(p,1),axis=1)>0).all() and 0<=p.min() and p.max()<50000
        b,r=[ranks(a,g) for a in (m[v],p)]
        k=np.load(LOCAL/'witness.npz')[v+'_reference'][g]
        d=(r<=10).astype(int)-(b<=10)
        effects.append(d)
        report[v]=dict(all=difference(r,b),known=difference(r[k],b[k]),cold=difference(r[~k],b[~k]),
                      folds=np.bincount(split['fold'],weights=d).astype(int).tolist())
        row=describe(key,r,p.shape[1],b,v,method,cmd,times.get('seconds'))
        row.update(baseline_version=CHAMP,baseline_r10=float((b<=10).mean()),validation_queries=len(ids),
            git_commit=head,train_seconds=times.get('train'),gpu_peak_mib=times.get('peak'),
            changed_queries=int((np.sort(p[:,:10],1)!=np.sort(m[v],1)).any(1).sum()))
        if p.shape[1]==10:
            row.update(candidate_generation_failures=None,reranking_failures=None)
        rows.append(row)
        errors.append((v,ids,b,r))
    ci=paired(sum(effects))
    enough=min(int(v.sum()) for v in effects)>=MIN_NET
    data=dict(rows=rows,stats=report,paired_ci=ci,details=detail,timing=times,
              minimum_net_per_view=MIN_NET,meets_threshold=enough,standalone=standalone)
    np.savez(OUT/(key+'.npz'),**{v:pred[v] for v in VIEWS})
    update_experiments(rows)
    log_errors(key,errors)
    note=key+' '+', '.join(f"{r['partition']} {r['r10']:.5f} +{r['new_hits']}/-{r['lost_hits']} net {r['delta_hits']:+d}" for r in rows)+f" vs v307. Paired sum CI {ci}. "+method
    with open('EXPERIMENT_STATE.md','a',encoding='utf8') as out:out.write('\n'+note+'\n')
    dst.write_text(json.dumps(data,indent=2))
    print(note,flush=True)

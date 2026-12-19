"""Separate local comparisons to the frozen, user-reported v401 champion."""
from pathlib import Path
import subprocess,json,hashlib
import numpy as np
from exchange_benchmark import current,VIEWS,ROOT,LOCAL,OUT as EX,ranks,MIN_NET
from audit_local_index import log_errors,difference
from audit_rank_disagreement import paired
from retrieval_audit import update_experiments,describe

OUT=ROOT/'v405_comparisons'
OUT.mkdir(exist_ok=True)
CHAMP='v401_overlap'
def champion():
    ids,g,old=current()
    f=np.load(ROOT/'v379_comparisons'/(CHAMP+'.npz'))
    r=json.loads(Path('releases',CHAMP,'submission_check.json').read_bytes())
    assert hashlib.sha256(Path(r['submission']).read_bytes()).hexdigest()==r['sha256']['submission']
    a={v:f[v] for v in VIEWS}
    assert all((ranks(a[v],g)<=10).sum()==r['local_validation'][v]['matches'] for v in VIEWS)
    return ids,g,a,old

def record(key,pred,cmd,method,times,detail=None):
    dst=OUT/(key+'.json')
    if dst.exists():return
    ids,g,a,old=champion()
    rows=[];errors=[];stats={};delta=[]
    version=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    fold=np.load(ROOT/'v235_cold_expansion/conditional.npz')
    assert np.array_equal(ids,fold['qids'])
    for v in VIEWS:
        p=pred[v]
        assert len(p)==len(g) and 0<=p.min() and p.max()<50000 and p.shape[1]>=10
        assert (np.diff(np.sort(p,1),axis=1)>0).all()
        r,b,c=[ranks(t,g) for t in (p,a[v],old[v])]
        d=(r<=10).astype(int)-(b<=10)
        delta.append(d)
        known=np.load(LOCAL/'witness.npz')[v+'_reference'][g]
        stats[v]=dict(vs401=difference(r,b),vs307=difference(r,c),
            known=difference(r[known],b[known]),absent=difference(r[~known],b[~known]),
            fold_net=np.bincount(fold['fold'],weights=d).astype(int).tolist())
        row=describe(key,r,p.shape[1],b,v,method,cmd,times['seconds'])
        row.update(git_commit=version,baseline_version=CHAMP,baseline_r10=float((b<=10).mean()),
            train_seconds=times.get('train'),gpu_peak_mib=times.get('peak'),validation_queries=len(g),
            changed_queries=int((np.sort(p[:,:10],1)!=np.sort(a[v],1)).any(1).sum()))
        if p.shape[1]==10:row.update(candidate_generation_failures=None,reranking_failures=None)
        rows.append(row)
        errors.append((v,ids,b,r))
    np.savez(OUT/(key+'.npz'),**pred)
    info=dict(rows=rows,stats=stats,timing=times,details=detail,paired_sum_ci=paired(sum(delta)),
              meets_threshold=all(e.sum()>=MIN_NET for e in delta))
    update_experiments(rows)
    log_errors(key,errors)
    note=key+' '+', '.join(f"{r['partition']} {r['r10']:.5f} +{r['new_hits']}/-{r['lost_hits']} net {r['delta_hits']:+d}" for r in rows)+' vs v401. '+method
    with open('EXPERIMENT_STATE.md','a',encoding='utf8') as f:f.write('\n'+note+'\n')
    dst.write_text(json.dumps(info,indent=2))
    print(note,flush=True)

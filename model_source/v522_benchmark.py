"""Paired benchmark against the pinned v522. Reports are separate from inference."""
from pathlib import Path
import hashlib,json,subprocess
from filelock import FileLock
import numpy as np
from v401_benchmark import champion as earlier, VIEWS,ROOT,OUT,LOCAL,ranks,difference,paired
from audit_local_index import log_errors
from retrieval_audit import describe,update_experiments
from local_postings import N,DEV
CHAMP='v522_odds'
FOLDER=ROOT/'v527_large'
FOLDER.mkdir(exist_ok=True)

def champion():
    ids,g,old,_=earlier()
    check=json.loads(Path('releases',CHAMP,'submission_check.json').read_bytes())
    assert hashlib.sha256(Path(check['submission']).read_bytes()).hexdigest()==check['sha256']['submission']
    saved=np.load(OUT/(CHAMP+'.npz'))
    a={v:saved[v] for v in VIEWS}
    for v in VIEWS:assert (ranks(a[v],g)<=10).sum()==check['local_validation'][v]['matches']
    return ids,g,a,old

def record(key,pred,cmd,method,times,detail=None,*,dev=None,baseline=None):
    dst=OUT/(key+'.json')
    if dst.exists():return json.loads(dst.read_bytes())
    ids,g,a,old=champion()
    stats={};rows=[];events=[];delta=[]
    group=np.load(ROOT/'v235_cold_expansion/conditional.npz')
    assert np.array_equal(group['qids'],ids)
    split=group['fold']
    label=CHAMP
    if baseline is not None:
        assert dev is None
        cfg=json.loads(Path('releases',baseline,'submission_check.json').read_bytes())
        assert cfg['version']==baseline and hashlib.sha256(Path(cfg['submission']).read_bytes()).hexdigest()==cfg['sha256']['submission']
        with np.load(OUT/(baseline+'.npz')) as archive:
            a={v:archive[v] for v in VIEWS}
        assert all((ranks(a[v],g)<=10).sum()==cfg['local_validation'][v]['matches'] for v in VIEWS)
        label=baseline
    if dev is not None:
        label,a,split=dev
        z=np.load(LOCAL/'layout.npz')
        ids,g=[z[f][N:N+DEV] for f in ('qids','gold')]
    for v in VIEWS:
        p=pred[v]
        assert p.shape[0]==len(g) and 0<=p.min()<=p.max()<50000
        assert (np.diff(np.sort(p,1),axis=1)>0).all() and p.shape[1]>=10
        r,b=ranks(p,g),ranks(a[v],g)
        step=(r<=10).astype(int)-(b<=10)
        delta.append(step)
        stats[v]=dict(change=difference(r,b),fold_net=np.bincount(split,weights=step).astype(int).tolist())
        if dev is None:
            w=np.load(LOCAL/'witness.npz')[v+'_reference'][g]
            stats[v].update(reference=difference(r[w],b[w]),absent=difference(r[~w],b[~w]),
                            vs401=difference(r,ranks(old[v],g)))
        part=('development_' if dev is not None else '')+v
        row=describe(key,r,p.shape[1],b,part,method,cmd,times['seconds'])
        row.update(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            baseline_version=label,baseline_r10=float((b<=10).mean()),validation_queries=len(g),
            changed_queries=int((np.sort(p[:,:10],1)!=np.sort(a[v][:,:10],1)).any(1).sum()),
            train_seconds=times.get('train'),gpu_peak_mib=times.get('peak'))
        if p.shape[1]==10:row.update(candidate_generation_failures=None,reranking_failures=None)
        rows.append(row)
        events.append((part,ids,b,r))
    report=dict(rows=rows,stats=stats,timing=times,details=detail,paired_sum_ci=paired(sum(delta)),
        meets_threshold=dev is None and all(d.sum()>=20 for d in delta),
        meets_40=dev is None and all(d.sum()>=40 for d in delta))
    note=key+' vs '+label+' '+', '.join(f"{r['partition']} {r['r10']:.5f} +{r['new_hits']}/-{r['lost_hits']} net {r['delta_hits']:+d}" for r in rows)+'. '+method
    # Serialize the ledger's read-modify-replace across independent CPU workers.
    with FileLock(str(OUT/'paired.lock')):
        if dst.exists():return json.loads(dst.read_bytes())
        np.savez(dst.with_suffix('.npz'),**pred)
        update_experiments(rows)
        log_errors(key,events)
        with open('EXPERIMENT_STATE.md','a',encoding='utf8') as f:f.write('\n'+note+'\n')
        dst.write_text(json.dumps(report,indent=2))
    print(note,flush=True)
    return report

def census():
    path=FOLDER/'census.json'
    if path.exists():return
    _,g,a,_=champion()
    stats={}
    for v in VIEWS:
        miss=ranks(a[v],g)>10
        k=np.load(LOCAL/'witness.npz')[v+'_reference'][g]
        union=~miss
        stats[v]={}
        for key in ('v459_passage_matched','v485_joint_market','v513_expression_market','v469_large'):
            r=ranks(np.load(OUT/(key+'.npz'))[v],g)
            union|=(r<=10)
            stats[v][key]=dict(change=difference(r,ranks(a[v],g)),cumulative_oracle=int(union.sum()),
                reference=int((k&miss&(r<=10)).sum()),missing=int((miss&(r>300)).sum()),
                recovered={i:int((miss&(r<=i)).sum()) for i in (1,5,10,25,50,100,200,300)})
        print(v,'union hits',int(union.sum()),flush=True)
    path.write_text(json.dumps(stats,indent=2))
if __name__=='__main__':census()

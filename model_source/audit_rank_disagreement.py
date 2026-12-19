"""Offline v241 comparison only. No training, promoted model, hybrid ranking file or test access."""
from pathlib import Path
import json,subprocess,time
import numpy as np
from audit_local_index import OUT,BASE,log_errors
from retrieval_audit import ranks_of,describe,update_experiments

def paired(delta):
    counts=np.bincount(delta+2,minlength=5)
    s=np.random.default_rng(264).multinomial(len(delta),counts/len(delta),size=20000)
    return np.percentile(s@np.arange(-2,3),[2.5,97.5]).tolist()

def rule(anchor,challenger,known,same,within=False):
    # One reference-backed first choice. Preserve any incumbent not scored by both systems.
    r=np.arange(len(anchor))
    first=known[challenger[:,:10]].argmax(1) if within else np.zeros(len(r),dtype='i')
    incoming=challenger[r,first]
    equal=challenger[:,None,:]==anchor[:,:,None]
    measured=equal.any(2)
    candidates=measured&(np.arange(10)>=5)&(equal.argmax(2)>=10)
    if same:candidates&=known[anchor]
    slot=np.where(candidates,equal.argmax(2),-1).argmax(1)
    act=known[incoming]&~(anchor==incoming[:,None]).any(1)&candidates.any(1)
    return act,slot,incoming

def check(witness=False,within=False):
    witness=witness or within
    p=np.load('outputs/v241_cold_uncertainty/predictions.npz')
    z=np.load(OUT/('witness.npz' if witness else 'exposure.npz'))
    meta=np.load(OUT/'layout.npz')
    qids=p['qids']
    assert np.array_equal(qids,meta['qids'][-len(qids):])
    tag='v267' if within else 'v266' if witness else 'v264'
    out=Path('outputs')/(tag+'_offline')
    out.mkdir(exist_ok=True)
    for same,method in ([(True,tag+'_within')] if within else [(False,tag+'_first'),(True,tag+'_reference')]):
        dst=out/(method+'.json')
        if dst.exists():continue
        changes=[];rows=[];errors=[]
        for view in ('main','alternate'):
            a=p[view+'_'+BASE]; b=z[view]
            begin=time.perf_counter()
            active,slot,item=rule(a,b,z[view+'_reference'],same,within)
            elapsed=time.perf_counter()-begin
            g=meta['gold'][-len(qids):]
            r=ranks_of(a,g)
            new=r.copy()
            new[active&(slot+1==r)]=np.iinfo(np.int32).max
            new[active&(item==g)]=slot[active&(item==g)]+1
            assert np.all(new[r<=5]==r[r<=5])
            row=describe(method,new,10,r,view,'counterfactual only, v241 on hold, no deployment',
                         'python audit_rank_disagreement.py'+(' --within' if within else ' --witness' if witness else ''),elapsed)
            row.update(validation_queries=len(g),baseline_version=BASE,baseline_r10=float((r<=10).mean()),
                       git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                       candidate_generation_failures=None,reranking_failures=None,
                       changed_queries=int(active.sum()),oracle=float(np.mean((r<=10)|(b[:,:10]==g[:,None]).any(1))))
            changes.append((new<=10).astype(int)-(r<=10))
            errors.append((view,qids,r,new))
            rows.append(row)
        ci=paired(sum(changes))
        update_experiments(rows)
        log_errors(method,errors)
        line=method+' offline only '+', '.join(f"{d['partition']} {d['r10']:.5f} {d['new_hits']}/{d['lost_hits']} in {d['changed_queries']}" for d in rows)+f", joint interval {ci}. No export."
        print(line)
        with open('EXPERIMENT_STATE.md','a',encoding='utf8') as f:f.write('\n'+line+'\n')
        dst.write_text(json.dumps(dict(rows=rows,paired_sum_ci=ci),indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--witness',action='store_true')
    p.add_argument('--within',action='store_true')
    check(**vars(p.parse_args()))

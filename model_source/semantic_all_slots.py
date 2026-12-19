"""v213. Audit formerly excluded indexed targets and allow one corroborated tail exchange."""
import json
import time
import subprocess
import numpy as np
from prepare_semantic_oof import OUT, SOURCE, WIDE
from slate_coverage import HEADS
from expanded_candidate_union import append_errors
from prepare_long_cross import save_npz
from retrieval_audit import describe, ranks_of, update_experiments


def score(ids, pool, value):
    # Pool absence is unknown, never an automatic vote against an incumbent.
    match = ids[:,:,None] == pool[:,None,:]
    return np.where(match.any(2), np.take_along_axis(value,match.argmax(2),1), 0.)


def compare(anchor, protected, proposed, known, pool, heads, evidence):
    tail = anchor[:,5:]
    prior = np.stack(heads,2)
    ok = (pool>=0) & (prior>0).all(2)
    ok &= ~(pool[:,:,None] == anchor[:,None,:]).any(2)
    pair = ok[:,:,None] & ~protected[:,None,:]
    worst = np.full(pair.shape,np.inf,dtype=np.float32)
    for value in heads:
        prev = score(tail,pool,value)
        pair &= (prev[:,None,:]>0) & (value[:,:,None]>prev[:,None,:])
        advantage = np.log(value.clip(1e-12))[:,:,None] - np.log(prev.clip(1e-12))[:,None,:]
        np.minimum(worst,advantage,out=worst)
    rank = (pool[:,:,None]==proposed[:,None,:]).any(2)
    indexed = known[pool]
    # Use a fixed rule. Controls distinguish a pure prior decision from semantic corroboration.
    old_sem = score(tail,proposed,evidence)
    new_sem = score(pool,proposed,evidence)
    semantic = rank[:,:,None] & (new_sem[:,:,None]>old_sem[:,None,:])
    # Missing incumbents have a lower score than the entire retrieved top ten.
    for tag, allowed in (("control",pair),("all",pair & semantic),
                         ("indexed",pair & semantic & indexed[:,:,None])):
        flat = np.where(allowed,worst,-np.inf).reshape(len(pool),-1)
        take = flat.max(1)>np.log(2.)
        row = np.flatnonzero(take)
        incoming,outgoing = np.divmod(flat[row].argmax(1),5)
        final = anchor.copy()
        final[row,5+outgoing] = pool[row,incoming]
        assert (np.diff(np.sort(final,axis=1),axis=1)>0).all()
        assert np.array_equal(final[:,:5],anchor[:,:5])
        yield tag,final,allowed.any(2),(allowed & (worst>np.log(2.))).any(2)


def run():
    rev = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    time0 = time.perf_counter()
    stats, errors, pred = [], [], {}
    with (np.load(OUT/"predictions.npz") as semantic, np.load(OUT/"ridge_held.npz") as raw,
          np.load(WIDE/"plan.npz") as w,np.load(SOURCE/"plan.npz") as p,
          np.load(OUT.parent/HEADS[0]/"predictions.npz") as left,
          np.load(OUT.parent/HEADS[1]/"predictions.npz") as right):
        qids, gold = w["qids"], w["gold"]
        assert all(np.array_equal(qids,z["qids"]) for z in (semantic,p,left,right))
        for i,v in enumerate(("main","alternate")):
            anchor,known = w[v+"_anchor"],w[v+"_known"]
            old = ranks_of(anchor,gold)
            protected = anchor[:,5:]!=p["anchor"][i,:,5:]
            pool = left[v+"_pool"]
            assert np.array_equal(pool,right[v+"_pool"])
            heads = [x[v+"_probability"] for x in (left,right)]
            candidates = semantic[v+"_v211_retriever"][:,:10]
            # Rank is all that matters. Give absent products the rank just below the top ten.
            strength = raw["scores"][:,:10] - raw["scores"][:,10:11]
            for policy,final,active,passed in compare(anchor,protected,candidates,known,pool,heads,strength):
                key = "v213_"+policy
                after = ranks_of(final,gold)
                target = pool==gold[:,None]
                potential = (old<=10) | target.any(1)
                row = describe(key,after,10,old,v,"historical_paired","semantic_all_slots.py",
                               time.perf_counter()-time0,candidate_hit=potential)
                changes = (final!=anchor).any(1)
                row.update(git_commit=rev,baseline_version="v197",baseline_r10=float((old<=10).mean()),
                           qwen_allowed=False,validation_queries=len(gold),oracle=float(potential.mean()),
                           changed_queries=int(changes.sum()),
                           indexed_count_changes=int((known[final].sum(1)!=known[anchor].sum(1)).sum()),
                           eligible_misses=int(((target & active).any(1)&(old>10)).sum()),
                           above_margin=int(((target & passed).any(1)&(old>10)).sum()))
                print(v,key,row["r10"],row["new_hits"],row["lost_hits"],row["changed_queries"],
                      row["eligible_misses"],row["above_margin"],flush=True)
                stats.append(row)
                errors.append((key,v,qids,old,after))
                pred[v+"_"+key] = final
    save_npz(OUT/"all_slots.npz",qids=qids,**pred)
    (OUT/"all_slots.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    update_experiments(stats)
    append_errors(errors)


if __name__=="__main__":
    run()

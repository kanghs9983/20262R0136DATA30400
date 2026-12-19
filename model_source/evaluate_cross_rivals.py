"""Assess incremental transfers without undoing the accepted v224 changes."""
import argparse
import json
import subprocess
import time
import numpy as np

from cross_rival_panels import OUT,BASE,CROSS,WIDE
from splade_full_mining import split
from evaluate_joint_splade import diagnose,choose
from slate_coverage import HEADS,SOURCE
from expanded_candidate_union import append_errors
from retrieval_audit import describe,ranks_of,update_experiments
from prepare_long_cross import save_npz


def diagnostics(items,score,truth):
    match=items==truth[:,None]
    label=np.where(match.any(1),match.argmax(1),16)
    out=diagnose(score,label)
    offered=match[:,10:]
    present=offered.any(1)
    out["wins_six"]=int(offered[np.arange(len(score)),score[:,10:16].argmax(1)].sum())
    out["above_none"]=int((score[:,10:16][offered]>score[present,16]).sum())
    return out


def record(key,view,qids,gold,anchor,base,after,eligible,extra):
    assert np.array_equal(after[:,:5],anchor[:,:5])
    assert np.array_equal(after[base!=anchor],base[base!=anchor])
    assert ((anchor!=after).sum(1)<=1).all() and (np.diff(np.sort(after,axis=1),axis=1)>0).all()
    before,control,result=(ranks_of(z,gold) for z in (anchor,base,after))
    possible=(control<=10)|eligible
    assert not ((result<=10)&~possible).any()
    row=describe(key,result,10,before,view,"historical_paired",extra["command"],
                 time.perf_counter()-extra["start"],candidate_hit=possible)
    row.update(git_commit=extra["commit"],baseline_version="v197",baseline_r10=float((before<=10).mean()),
               validation_queries=len(gold),qwen_allowed=False,train_seconds=extra["train_seconds"],
               inference_seconds=extra["inference_seconds"],gpu_peak_mib=extra["gpu_mib"],
               changed_queries=int((after!=anchor).any(1).sum()),
               additional_changes=int((after!=base).any(1).sum()),
               incremental_new=int(((result<=10)&(control>10)).sum()),
               incremental_lost=int(((result>10)&(control<=10)).sum()))
    print(view,key,row["r10"],row["new_hits"],row["lost_hits"],row["additional_changes"],flush=True)
    return row,(key,view,qids,before,result)


def finish(stem,metrics,errors,pred,qids,audit):
    save_npz(OUT/(stem+"_predictions.npz"),qids=qids,**pred)
    for name,obj in (("metrics",metrics),("audit",audit)):
        (OUT/(stem+"_"+name+".json")).write_text(json.dumps(obj,indent=2)+"\n")
    update_experiments(metrics)
    append_errors(errors)


def run(version="v227"):
    artifact="joint"+version[1:]
    params=json.loads((OUT/(artifact+".json")).read_bytes())
    params.update(start=time.perf_counter(),command="evaluate_cross_rivals.py --version "+version,
                  commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip())
    ids,train,_=split()
    metrics,errors,pred,audit=[],[],{},{}
    with (np.load(OUT/"panels.npz") as data,np.load(OUT/(artifact+".npz")) as model,
          np.load(OUT/"labels.npz") as labels,np.load(BASE/"predictions.npz") as previous,
          np.load(CROSS/"scores.npz") as frozen,np.load(WIDE/"plan.npz") as wide,
          np.load(SOURCE/"plan.npz") as plan,np.load(OUT.parent/HEADS[0]/"predictions.npz") as a,
          np.load(OUT.parent/HEADS[1]/"predictions.npz") as b):
        qids,gold=wide["qids"],wide["gold"]
        assert all(np.array_equal(qids,z["qids"]) for z in (data,previous,frozen,plan,a,b))
        items=data["items"][len(train):]
        raw=model["scores"]
        assert np.isfinite(raw).all() and raw.shape==(8800,17)
        chk=labels["partition"]==1
        assert not np.intersect1d(ids[train[~chk]],np.r_[ids[train[chk]],ids[15200:]]).size
        audit["fit_monitor"]=diagnose(model["check"],labels["labels"][chk])
        audit["development"]=diagnostics(items[:800],raw[:800],ids[15200:16000])
        print("dev",audit["development"],flush=True)
        for i,v in enumerate(("main","alternate")):
            section=slice(800+4000*i,800+4000*(i+1))
            panel=items[section]
            assert np.array_equal(panel,frozen["panels"][i,0])
            old=frozen["scores"][i,0]
            values=raw[section]
            anchor=wide[v+"_anchor"]
            base=previous[v+"_v224_none_veto"]
            assert np.array_equal(panel[:,:10],anchor)
            free=(anchor==base).all(1)
            sources=[(z[v+"_pool"],z[v+"_probability"]) for z in (a,b)]
            eligible=(panel[:,10:]==gold[:,None]).any(1)&free
            audit[v]={"v224":diagnostics(panel,old,gold),version:diagnostics(panel,values,gold)}
            print(v,[(k,t["true_additions"],t["wins_six"],t["above_none"]) for k,t in audit[v].items()],flush=True)
            for tag,proposal in choose(panel,values,plan["anchor"][i],sources):
                if tag=="margin":
                    continue
                result=np.where(free[:,None],proposal,base)
                key=version+"_"+tag
                row,err=record(key,v,qids,gold,anchor,base,result,eligible,params)
                pred[v+"_"+key]=result
                metrics.append(row)
                errors.append(err)
    finish(version,metrics,errors,pred,qids,audit)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--version",choices=["v227","v228"],default="v227")
    run(parser.parse_args().version)

"""Turn novel span evidence off/on under frozen v241 folds. Never choose on held scores."""
import json,subprocess,time
import numpy as np
from threadpoolctl import threadpool_limits
from conditional_blocks import OUT,BASE,CAP,VIEWS,split
from cold_uncertainty import OUT as SAFE,safe
from audit_champion import paired,data,hit,CHAMP
from retrieval_audit import update_experiments,describe,ranks_of
from expanded_candidate_union import append_errors


def replay(c,params,delta):
    mu,sd,beta,cov=params
    x=((c["x"]-mu)/sd).clip(-6,6)
    s=x@beta+delta
    ok=c["valid"]&~c["known"]
    result=c["anchor"].copy()
    put=np.argsort(-np.where(ok[:,5:],s[:,5:],-np.inf),axis=1,kind="stable")+5
    drop=np.argsort(np.where(c["protect"],np.inf,s[:,:5]),axis=1,kind="stable")
    rows=np.arange(len(s))
    for k in range(3):
        a,b=put[:,k],drop[:,k]
        diff=x[rows,a]-x[rows,b]
        se=np.sqrt(((diff@cov)*diff).sum(1).clip(min=0))
        use=np.flatnonzero(ok[rows,a]&~c["protect"][rows,b]&(s[rows,a]-s[rows,b]>se))
        result[use,5+b[use]]=c["items"][use,a[use]]
    return result


def run(folder=OUT,version="v251",suffix=""):
    rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    w,p,_,fold=data()
    y=w["gold"]
    ids,train,_=split()
    z=np.load(folder/"neural.npz")
    prep=np.load(folder/"encoded.npz")
    s=np.load(BASE/"scores.npz")
    items=np.load(BASE/"items.npz")["items"][15200:]
    fixed=np.vstack([s["dev"][:,:64],s["held"][:,:64]])
    def ranks(logit):
        a=np.take_along_axis(items,(-logit).argsort(axis=1,kind="stable"),1)
        return ranks_of(a,ids[15200:])
    a,b=ranks(fixed),ranks(fixed+z["blind"+suffix])
    comparison=(b<=10).astype(int)-(a<=10)
    summary={"dev":paired(comparison[:800]),"held":paired(comparison[800:])}
    print(summary,flush=True)
    rows,errors,cache,changes=[],[],{},[]
    for v in VIEWS:
        c=dict(np.load(CAP/(v+".npz")))
        assert np.array_equal(c["qids"],w["qids"])
        base=p[v+"_"+CHAMP]
        old=ranks_of(base,y)
        cmd="conditional_blocks.py then conditional_replay.py" if version=="v251" else "ordered_witness.py then conditional_replay.py order"
        log=describe(version+"_blind",b[800:],64,old,v,"catalog 64 only",cmd)
        errors.append((version+"_blind",v,w["qids"],old,b[800:]))
        before=time.perf_counter()
        out=base.copy()
        for k in range(4):
            ix=fold==k
            part={key:value[ix] for key,value in c.items()}
            with np.load(SAFE/f"fold{k}.npz") as par:
                params=[par[key] for key in ("mu","sd","beta","cov")]
            control=replay(part,params,0.)
            assert np.array_equal(control,base[ix]) and np.array_equal(control,safe(part,params))
            out[ix]=replay(part,params,z[v+suffix][ix])
        elapsed=time.perf_counter()-before
        assert np.array_equal(out[:,:5],base[:,:5]) and (np.diff(np.sort(out),axis=1)>0).all()
        possible=hit(c["anchor"],y)|(((c["items"][:,5:]==y[:,None])&c["valid"][:,5:]).any(1)&(~c["protect"]).any(1))
        assert not (hit(out,y)&~possible).any()
        key=version+"_conditional"
        after=ranks_of(out,y)
        diff=(after<=10).astype(int)-(old<=10)
        changes.append(diff)
        row=describe(key,after,10,old,v,"frozen historical paired replay",log["reproduce"],candidate_hit=possible)
        row.update(inference_seconds=elapsed,changed_queries=int((out!=base).any(1).sum()),
                   fold_nets=np.bincount(fold,weights=diff).astype(int).tolist())
        for record in [log,row]:
            record.update(git_commit=rev,validation_queries=len(y),baseline_version=CHAMP,
                          baseline_r10=float((old<=10).mean()),fit_queries=int(z["fit"]),
                          train_seconds=float(z["train"]),feature_seconds=float(prep["seconds"]),
                          inference_seconds_shared=float(z["seconds"]),gpu_peak_mib=float(max(z["peak"],prep["peak"])))
            rows.append(record)
        errors.append((key,v,w["qids"],old,after))
        cache[v]=out
        print(v,log["r10"],row["r10"],row["new_hits"],row["lost_hits"],row["fold_nets"],row["changed_queries"],flush=True)
    summary["final"]=paired(sum(changes))
    np.savez(folder/("replay"+suffix+".npz"),**cache)
    (folder/("metrics"+suffix+".json")).write_text(json.dumps(dict(rows=rows,summary=summary),indent=2))
    return rows,errors


if __name__=="__main__":
    import sys
    with threadpool_limits(3):
        if sys.argv[1:]==["order"]:
            from ordered_witness import OUT as DEST
            rows,errors=run(DEST,"v252")
            nr,ne=run(DEST,"v252_null","_null")
            rows.extend(nr)
            errors.extend(ne)
        else:
            assert not sys.argv[1:]
            rows,errors=run()
        update_experiments(rows)
        append_errors(errors)

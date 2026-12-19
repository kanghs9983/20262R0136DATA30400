"""Read-only v241 provenance, paired counterfactuals and actual proposal funnel."""
import ast, csv, json, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from three_way_retrieval import sources
from splade_full_mining import split
from cold_capacity import HEADS,VIEWS,OUT as CAP

ROOT=Path("outputs")
OUT=ROOT/"v246_audit"
CHAMP="v241_uncertainty"


def paired(d):
    # Resample unique products. Each paired difference may be a sum over views.
    val,cnt=np.unique(d,return_counts=True)
    dist=np.random.default_rng(246).multinomial(len(d),cnt/len(d),size=20000)@val
    n=int(np.count_nonzero(d))
    return dict(net=int(d.sum()),ci95=np.percentile(dist,[2.5,97.5]).tolist(),
                positive=int((d>0).sum()),negative=int((d<0).sum()),
                sign_p=binomtest(int((d>0).sum()),n).pvalue if n else 1.)


def inventory():
    paths=sorted(list(Path().glob("*.py"))+list(Path("sagemaker").rglob("*.py")))
    mods={p.stem for p in paths}
    manifest=[]
    for p in paths:
        body=p.read_text(encoding="utf-8-sig")
        tree=ast.parse(body)
        imports=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom) and n.module in mods]
        flags=[s for s in ["GroupKFold","KFold(","train_test_split","test_queries","gold","timestamp",
                             "category_path","allow_pickle=True","fit_transform","qwen","np.random"] if s in body]
        manifest.append([str(p),len(body.splitlines())," ".join(sorted(set(imports)))," ".join(flags)])
    with (OUT/"inventory.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["script","lines","local_from_imports","review_flags"])
        w.writerows(manifest)
    with (ROOT/"experiments.csv").open(encoding="utf-8-sig",newline="") as f:
        history=list(csv.DictReader(f))
    return dict(scripts=len(paths),lines=sum(r[1] for r in manifest),history=len(history),
                names=len(set(r["experiment"] for r in history)),
                partitions=Counter(r["partition"] for r in history),
                without_commit=sum(not r["git_commit"] for r in history))


def data():
    w=np.load(ROOT/"v200_wide_titles/plan.npz")
    p=np.load(ROOT/"v241_cold_uncertainty/predictions.npz")
    heads=[np.load(ROOT/h/"predictions.npz") for h in HEADS]
    f=np.load(CAP/"conditional.npz")
    y=w["gold"]
    ids,train,_=split()
    assert len(np.unique(y))==len(y)==len(np.unique(w["qids"]))==4000
    assert np.array_equal(ids[16000:],y) and not np.intersect1d(ids[train],y).size
    assert (w["main_known"][y]^w["alternate_known"][y]).all()
    assert all(np.array_equal(w["qids"],z["qids"]) for z in [p,f,*heads])
    return w,p,heads,f["fold"]


def hit(rows,y):
    return (rows==y[:,None]).any(1)


def rank(rows,y):
    yes=rows==y[:,None]
    return np.where(yes.any(1),1+yes.argmax(1),50001)


def group_counts(sets,mask):
    return {k:int((v&mask).sum()) for k,v in sets.items()}


def main():
    OUT.mkdir(exist_ok=True)
    cfg=json.load(open(ROOT/"best_config.json"))
    sha=hashlib.sha256(Path(cfg["submission"]).read_bytes()).hexdigest()
    assert cfg["version"]==CHAMP and sha==cfg["sha256"]["submission"]
    res=dict(inventory=inventory(),sha=sha)
    w,p,h,fold=data()
    y=w["gold"]
    old=np.load(ROOT/"v38_lexical_translation/benchmark.npz")
    assert np.array_equal(old["qids"],w["qids"]) and np.array_equal(y,old["gold"])
    retr=[r[16000:] for r in sources()]
    late=np.load(ROOT/"v237_colbert_recall/search.npz")
    assert np.array_equal(late["qids"],w["qids"])
    retr.extend([late["rank"][:,:300],np.load(ROOT/"v238_contrastive_e5/search.npz")["adapted"][800:]])
    names=["tfidf","splade","joint_e5","late","adapted"]
    ranks=np.stack([rank(r,y) for r in retr])
    res["retrieval"]={k:[int((r<=t).sum()) for t in [10,50,100,200,300]]
                      for k,r in zip(names+["union_per_source"],[*ranks,ranks.min(0)])}
    d240=np.load(CAP/"predictions.npz")
    assert np.array_equal(w["qids"],d240["qids"])
    mask=w["main_known"][y]
    final,comparisons,decision=[],{},{}
    out={}
    for v in VIEWS:
        c=np.load(CAP/(v+".npz"))
        assert np.array_equal(w["qids"],c["qids"])
        pool=h[0][v+"_pool"]
        assert np.array_equal(pool,h[1][v+"_pool"])
        a,b=[z[v+"_probability"] for z in h]
        indexed=w[v+"_known"][y]
        pre=hit(c["anchor"],y)
        post=hit(p[v+"_"+CHAMP],y)
        final.append(post)
        access=hit(pool,y)|pre
        scorable=((pool==y[:,None])&(a>0)&(b>0)).any(1)|pre
        offered=((c["items"][:,5:]==y[:,None])&c["valid"][:,5:]).any(1)|pre
        eligible=(offered&(~c["protect"]).any(1))|pre
        order=np.argsort(-np.where((pool>=0)&(a>0)&(b>0),np.sqrt(a*b),-1.),axis=1,kind="stable")
        r=rank(np.take_along_axis(pool,order,1),y)
        union=ranks.min(0)<=300
        funnel=[np.ones_like(pre),access,scorable,offered,eligible,post]
        assert all((x|~z).all() for x,z in zip(funnel,funnel[1:]))
        reasons=["not_in_legacy","no_two_scores","screened","no_slot","decision"]
        code=np.sum(funnel,axis=0)-1
        sets=dict(base160=hit(old["original"],y),raw_pool=hit(pool,y),union=union,
                  extra_outside_legacy=union&~access,legacy_outside_union=access&~union,
                  accessible=access,scorable=scorable,offered=offered,eligible=eligible,
                  anchor235=pre,final=post,new=post&~pre,lost=pre&~post,
                  screened_indexed=(code==2)&indexed,decision_miss_new=(code==4)&~pre,
                  **{name:code==i for i,name in enumerate(reasons)})
        for lo,hi in zip([1,11,21,51,101,301],[10,20,50,100,300,499]):
            sets[f"joint_{lo}_{hi}_miss"]=(r>=lo)&(r<=hi)&~post&scorable
        sets.update({k+"_top10_rescue":(rk<=10)&~post for k,rk in zip(names,ranks)})
        res[v]={key:group_counts(sets,z) for key,z in zip(["all","indexed","cold"],[pre|~pre,indexed,~indexed])}
        decision[v]=code
        out[v+"_rank"]=r
        out[v+"_code"]=code
        for k,base in [("v235",pre),("v240",hit(d240[v+"_v240_unrestricted"],y))]:
            comparisons.setdefault(k,[]).append(post.astype(int)-base)
        print(v,res[v]["all"],flush=True)
    for tag,(x,z) in comparisons.items():
        res[tag]=dict(main=paired(x),alternate=paired(z),sum_views_by_product=paired(x+z))
    warm,cold=np.where(mask,*final),np.where(~mask,*final)
    res["paired"]={"both":int((warm&cold).sum()),"neither":int((~warm&~cold).sum()),
                   "indexed_only":int((warm&~cold).sum()),"cold_only":int((~warm&cold).sum())}
    print(res["retrieval"],res["paired"],res["v240"],res["v235"])
    np.savez(OUT/"stages.npz",retrieval=ranks,warm=warm,cold=cold,fold=fold,**out)
    (OUT/"audit.json").write_text(json.dumps(res,indent=2))


if __name__=="__main__":
    main()

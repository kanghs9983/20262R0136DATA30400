"""v230. Catalog TF-IDF, max-pooled SPLADE and joint E5. No fitted task labels."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import time
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from threadpoolctl import threadpool_limits
from memory_views import words
from sparse_memory_encode import load_tokens
from splade_full_mining import OUT as MINE,CACHE,WIDE,split
from e5_catalog_gpu import OUT as E5
from retrieval_audit import describe,ranks_of,update_experiments
from expanded_candidate_union import append_errors

OUT=Path("outputs/v230_three_way")
METHODS=("tfidf","splade","e5")


def lexical(folder=OUT,official=None):
    if (folder/"tfidf_rank.npz").exists():
        return
    t=time.perf_counter()
    ids,rv,doc,idf,special=load_tokens()
    assert np.array_equal(ids,split()[0])
    if official is not None:
        rv=official
    # Catalog vocabulary, natural term frequency, remove only very common word pieces.
    x=words(doc,len(idf))
    fit=TfidfTransformer(sublinear_tf=True).fit(x)
    weight=fit.idf_.astype(np.float32)
    weight[(weight<2.0)|(weight>=np.log(50001)+1-1e-5)]=0
    weight[special]=0
    fit.idf_=weight
    d=fit.transform(x)
    q=fit.transform(words(rv.reshape(-1,rv.shape[-1]),len(idf)))
    whole=fit.transform(words(rv.reshape(len(rv),-1),len(idf)))
    for name,m in (("product",d),("review",q),("query",whole)):
        m.eliminate_zeros()
        m.sort_indices()
        if name!="product" or official is None:
            sparse.save_npz(folder/(name+".npz"),m,compressed=False)
    bank=d.T.tocsr()
    def retrieve(i):
        raw=(whole[i:i+64]@bank).toarray()
        pos=np.argpartition(-raw,299,axis=1)[:,:300]
        values=np.take_along_axis(raw,pos,1)
        o=np.argsort(-values,axis=1,kind="stable")
        return np.take_along_axis(pos,o,1).astype(np.int32),np.take_along_axis(values,o,1)
    with ThreadPoolExecutor(4) as workers:
        candidates,values=map(np.vstack,zip(*workers.map(retrieve,range(0,len(rv),64))))
    elapsed=time.perf_counter()-t
    np.savez(folder/"tfidf_rank.npz",rank=candidates,values=values,seconds=elapsed)
    print("TF-IDF",candidates.shape,round(elapsed,2),flush=True)


def sources():
    with (np.load(OUT/"tfidf_rank.npz") as x,np.load(MINE/"fit_pool.npz") as s,
          np.load(CACHE/"catalog.npz") as h,np.load(E5/"retrieval.npz") as e):
        return [x["rank"],np.vstack([s["items"],h["rank"]]),e["joint"]]


def merge():
    dest=OUT/"union.npz"
    if dest.exists():
        return
    start=time.perf_counter()
    routes=sources()
    rank=np.empty_like(routes[0])
    order=np.arange(300)
    reciprocal=1/(30.+order+1)
    for i,views in enumerate(zip(*routes,strict=True)):
        item=np.concatenate(views)
        uniq,inv=np.unique(item,return_inverse=True)
        score=np.bincount(inv,weights=np.tile(reciprocal,3))
        rank[i]=uniq[np.argsort(-score,kind="stable")[:300]]
    assert (np.diff(np.sort(rank),axis=1)>0).all()
    np.savez(dest,rank=rank,seconds=time.perf_counter()-start)


def evaluate():
    rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    ids,train,_=split()
    a,s,e=sources()
    errors,metrics=[],[]
    with (np.load(OUT/"union.npz") as r,np.load(WIDE/"plan.npz") as w,
          np.load(OUT/"tfidf_rank.npz") as x):
        qids,gold=w["qids"],w["gold"]
        summary={}
        hits=np.stack([z[16000:]==gold[:,None] for z in (a,s,e)],1)
        for k in (10,40,100,200,300):
            good=hits[:,:,:k].any(2)
            summary[k]=dict(union=int(good.any(1).sum()),unique=(good&(good.sum(1)==1)[:,None]).sum(0).tolist())
        print("union and exclusive TF-IDF / SPLADE / E5",summary,flush=True)
        for tag,z,sec in (("tfidf",a,float(x["seconds"])),("rrf",r["rank"],float(r["seconds"]))):
            key="v230_"+tag
            rank=ranks_of(z[16000:],gold)
            print(tag,"fit/dev/held",[(int((z[rows,:10]==ids[rows,None]).any(1).sum()),len(rows))
                   for rows in (train,np.arange(15200,16000),np.arange(16000,20000))],flush=True)
            for v in ("main","alternate"):
                before=ranks_of(w[v+"_anchor"],gold)
                row=describe(key,rank,300,before,v,"retrieval_only","three_way_retrieval.py",sec)
                row.update(git_commit=rev,baseline_version="v197",baseline_r10=float((before<=10).mean()),
                           validation_queries=len(gold),qwen_allowed=False,inference_seconds=sec)
                metrics.append(row)
                errors.append((key,v,qids,before,rank))
                print(v,key,row["r10"],row["r100"],row["r300"],row["new_hits"],row["lost_hits"],flush=True)
        (OUT/"oracle.json").write_text(json.dumps(summary,indent=2))
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    update_experiments(metrics)
    append_errors(errors)


if __name__=="__main__":
    with threadpool_limits(1):
        OUT.mkdir(exist_ok=True)
        lexical()
        merge()
        evaluate()

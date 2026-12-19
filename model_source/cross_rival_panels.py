"""v227. Train with independent off-SPLADE rivals in the incoming positions."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from splade_full_mining import OUT as MINE,CACHE,split,WIDE
from joint_splade_panels import OUT as BASE,token_block
from memory_views import encoding,words
from sparse_memory_encode import load_tokens,windows

OUT=Path("outputs/v227_cross_rivals")
CROSS=OUT.parent/"v225_complementary"


def mix(shortlist,outside):
    # Six additional v222 proposals are reserved for v224. Use two others in this panel.
    return np.column_stack([shortlist[:,:6],outside[:,:4],shortlist[:,12:14],outside[:,4:8]])


def prepare():
    OUT.mkdir(exist_ok=True)
    ids,train,fold=split()
    with (np.load(MINE/"fit_pool.npz") as mined,np.load(MINE/"v222_scores.npz") as scorer,
          np.load(MINE/"outside.npz") as secondary,np.load(BASE/"labels.npz") as base,
          np.load(OUT.parent/"v102_long_cross/training_tokens.npz") as tok,
          np.load(OUT.parent/"v128_transfer/local_mapping.npz") as mapping,
          np.load(CROSS/"scores.npz") as cross,np.load(WIDE/"plan.npz") as wide):
        assert np.array_equal(scorer["fold"],fold) and secondary["valid"].all()
        raw=mined["items"][:,:40]
        def order(items,values):
            return np.take_along_axis(items,np.argsort(-values,axis=1,kind="stable"),1)
        fit=mix(order(raw[train],scorer["oof"]),secondary["items"])
        # Independent diagnostic inputs use the same v102 full-catalog retrieval as v224.
        inv=np.argsort(mapping["catalog_permutation"])
        candidates=inv[tok["dev_items"]]
        dev_rivals=np.array([[p for p in dict.fromkeys(r) if p not in pool][:8]
                             for r,pool in zip(candidates,raw[15200:],strict=True)])
        dev=mix(order(raw[15200:],scorer["dev"]),dev_rivals)
        assert np.array_equal(ids[15200:16000],inv[tok["dev_target"]])
        assert np.array_equal(wide["qids"],cross["qids"])
        held=cross["panels"][:,0]
        for i,v in enumerate(("main","alternate")):
            assert np.array_equal(held[i,:,:10],wide[v+"_anchor"])
        items=np.vstack([fit,dev,*held]).astype(np.int32)
        rows=np.r_[train,15200:16000,16000:20000,16000:20000]
        assert (np.diff(np.sort(items,axis=1),axis=1)>0).all()
        assert items.min()>=0 and items.max()<50000
        assert not np.intersect1d(ids[train],ids[15200:]).size
        hit=fit==ids[train,None]
        labels=np.where(hit.any(1),hit.argmax(1),16)
        np.savez_compressed(OUT/"panels.npz",qids=wide["qids"],items=items,rows=rows)
        np.savez_compressed(OUT/"labels.npz",labels=labels,partition=base["partition"])
        print("fit monitor split",np.bincount(base["partition"]),"natural positive rank counts",hit.sum(0),flush=True)
        return rows,items


def build():
    rows,items=prepare()
    _,rv,doc,idf,special=load_tokens()
    x,d=encoding("splade"),encoding("splade","catalog")
    literal=words(windows(rv,idf,special),x.shape[1]).sign()
    exact=words(doc[:,:64],x.shape[1]).sign()
    rarity=np.log1p(len(doc)/(1+np.bincount(d.indices,minlength=d.shape[1])))
    rarity[special]=0
    for first in range(0,len(rows),2000):
        path=OUT/f"token_{first:05}.npz"
        if path.exists():
            continue
        ts,fs=[],[]
        for start in range(first,min(first+2000,len(rows)),128):
            sl=slice(start,min(first+2000,start+128))
            pairs=[token_block(x,d,literal,exact,rarity,rows[sl],items[sl],j) for j in range(5)]
            ts.append(np.stack([t for t,_ in pairs],2))
            fs.append(np.stack([f for _,f in pairs],2))
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f,token=np.concatenate(ts),summary=np.concatenate(fs))
        path.with_suffix(".tmp").replace(path)
        if first%6000==0:
            print("encoded",first+sum(map(len,ts)),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        build()

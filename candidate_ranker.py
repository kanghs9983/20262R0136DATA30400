"""Recompute the release_clock pool and first listwise ranker from channel outputs.
lookup, merge and design are copied from model_source/choice_fusion.py.
"""
import hashlib
from pathlib import Path
import numpy as np


def lookup(p,rank,score,fill=np.nan):
    """Gather catalog scores. A padded -1 is missing on either side."""
    if rank.shape!=score.shape or len(rank)!=len(p):
        raise ValueError('Mismatched score or query dimensions')
    if any(a.size and (a.min() < -1 or a.max() >= 50000) for a in (p,rank)):
        raise ValueError('Unexpected catalog index')
    out=np.empty(p.shape,dtype='d')
    # Reserve a private column for padding so -1 never aliases a live item.
    tmp=np.full((48,50001),fill,dtype='d')
    for i in range(0,len(p),48):
        s=slice(i,i+48)
        k=np.arange(len(p[s]))[:,None]
        tmp[k,rank[s]]=score[s]
        tmp[:len(p[s]),-1]=fill
        out[s]=tmp[k,p[s]]
        tmp[k,rank[s]]=fill
    return out


def merge(src):
    nominees=np.column_stack([src['cat'][:,:196],src['neural'][:,:32],src['tree'][:,:32],
                              src['wide'][:,:40],src['cat'][:,196:]])
    p=np.stack([row[np.sort(np.unique(row,return_index=True)[1])[:300]] for row in nominees])
    assert (np.diff(np.sort(p,axis=1),axis=1)>0).all()
    return p


def design(src,p):
    k=src['known'][p]
    feats=[k.astype('f')]
    for key in ('cat','wide','tree','neural'):
        rank=src[key]
        score=src[key+'_score']
        val=lookup(p,rank,score)
        available=np.isfinite(val)
        active=k if key in ('tree','neural') else np.ones_like(k)
        # A missing score contributes no positive evidence beyond the channel's
        # actual censoring point. Reference scores are undefined on cold products.
        floor=score[:,-1:]
        x=np.where(available,val,floor)
        for part in [active] if key in ('tree','neural') else [k,~k]:
            feats.extend([part*np.clip(x+5,-6,9),part*available,
                          part*np.maximum(0,x+2),part*np.maximum(0,-5-x)])
    return np.stack(feats,axis=2).astype('f')


def rebuild(known):
    folder = Path(__file__).resolve().parent / "assets/retrieval"
    channels = {}
    for name in ("cat", "neural", "tree", "wide"):
        with np.load(folder / (name + ".npz")) as z:
            channels[name] = z["rows"].astype(np.int32) - 1
            channels[name + "_score"] = z["score"]
    with np.load(folder / "ranker.npz") as z:
        beta, expected = z["beta"], z["score_sha256"].item()
    pools, logits = [], []
    for i in range(0, len(channels["cat"]), 384):
        x = {k: v[i:i+384] for k, v in channels.items()}
        x["known"] = known
        p = merge(x)
        pools.append(p)
        logits.append(design(x, p) @ beta)
    scores = np.vstack(logits)
    matches = hashlib.sha256(scores.astype("<f8").tobytes()).hexdigest() == expected
    print("First listwise ranker byte match on this BLAS build:", matches)
    return np.vstack(pools), scores


if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "assets/model/market.npz"
    with np.load(path) as m:
        pool, values = rebuild(m["known"])
        np.testing.assert_array_equal(pool, m["candidate"])
        if not np.isfinite(values).all():
            raise ValueError("Non-finite candidate score")
    print("PASS exact candidate order for", len(pool), "queries of width", pool.shape[1])

"""v220: mine full-catalog challengers without any product labels or fitted task scores."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from memory_views import OUT as CACHE, encoding
from wide_title_plan import OUT as WIDE

OUT = Path("outputs/v220_splade_mining")
MINED = OUT.parent/"v209_oof_rivals/mined.npz"


def split():
    with (np.load(MINED) as m, np.load(CACHE/"layout.npz") as z, np.load(WIDE/"plan.npz") as w):
        ids = z["ids"]
        inv = np.full(50000, -1, np.int32)
        inv[ids] = np.arange(len(ids))
        train = inv[m["target"]]
        assert len(np.unique(ids)) == 20000 and ((train >= 0) & (train < 15200)).all()
        assert np.array_equal(w["gold"], ids[16000:])
        return ids, train, m["fold"]


def mine():
    OUT.mkdir(exist_ok=True)
    if (OUT/"fit_pool.npz").exists():
        return
    start = time.perf_counter()
    ids, train, fold = split()
    q = encoding("splade")[:80000]
    bank = encoding("splade","catalog").T.tocsr()
    assert bank.shape[1] == 50000
    merged = q[::5]
    for j in range(1,5):
        merged = merged.maximum(q[j::5])
    merged.sort_indices()
    print("frozen index", merged.shape,bank.shape,flush=True)

    def block(first):
        values = (merged[first:first+64] @ bank).toarray()
        idx = np.argpartition(-values,300,axis=1)[:,:300]
        top = np.take_along_axis(values,idx,1)
        order = np.argsort(-top,axis=1,kind="stable")
        return np.take_along_axis(idx,order,1).astype(np.int32),np.take_along_axis(top,order,1)

    parts = []
    with ThreadPoolExecutor(4) as workers:
        for i,part in enumerate(workers.map(block,range(0,16000,64))):
            parts.append(part)
            if (i+1)%50==0:
                print((i+1)*64,round(time.perf_counter()-start,1),flush=True)
    candidates,scores = [np.vstack(a) for a in zip(*parts)]
    assert np.isfinite(scores).all() and (np.diff(scores,axis=1)<=0).all()
    assert (np.diff(np.sort(candidates,axis=1),axis=1)>0).all()
    np.savez_compressed(OUT/"fit_pool.npz",items=candidates,scores=scores,seconds=time.perf_counter()-start)
    for rows in (train,np.arange(15200,16000)):
        match = candidates[rows]==ids[rows,None]
        print(len(rows),[int(match[:,:k].any(1).sum()) for k in (10,40,100,200,300)],flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        mine()

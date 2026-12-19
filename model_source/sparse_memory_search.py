"""Retrieve from split review banks, keeping paired proxy and disjoint references separate."""
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from memory_views import OUT,SLOTS,combine,search,encoding
from wide_title_plan import OUT as WIDE


def bank_cases(ids):
    # A product may supply reference slots for a fit query. All query slots are disjoint.
    # Randomly hide half of the targets, matching the proxy mixture and never forcing a positive.
    with np.load(WIDE/"plan.npz") as w:
        assert np.array_equal(ids[16000:],w["gold"])
        held = np.arange(16000,20000)
        rng = np.random.default_rng(304215)
        # Fit on one split and evaluate the frozen function in both proxy views.
        fit = rng.permutation(15200)
        yield "fit",fit[:6000],np.r_[fit[:3000],fit[6000:]],*SLOTS["main"]
        for v in SLOTS:
            reference = np.flatnonzero(w[v+"_known"][ids])
            assert len(reference)==18000
            yield v,held,reference,*SLOTS[v]
        yield "strict",held,np.arange(16000),list(range(5)),list(range(5))


def run(name):
    start = time.perf_counter()
    with np.load(OUT/"layout.npz") as z:
        ids,valid=z["ids"],z["unique"]
    x = encoding(name)
    result = {}
    for v,rows,bank,left,right in bank_cases(ids):
        assert not np.intersect1d(rows,bank).size or not set(left).intersection(right)
        query = combine(x,rows,left,valid)
        memory = combine(x,bank,right,valid)
        index,values = search(query,memory,bank,20)
        result[v+"_rows"],result[v+"_scores"]=index,values
        print(name,v,"R20 count",int((index==rows[:,None]).any(1).sum()),flush=True)
    np.savez_compressed(OUT/(name+"_memory.npz"),**result,seconds=time.perf_counter()-start)


if __name__=="__main__":
    with threadpool_limits(4):
        for method in ("tfidf","splade","e5"):
            if (OUT/(method+"_memory.npz")).exists():
                continue
            if method!="tfidf":
                for attempt in range(180):
                    if (OUT/(method+"_reviews_095000.npz")).exists():
                        break
                    time.sleep(4)
                else:
                    raise RuntimeError("Review encodings incomplete")
            run(method)

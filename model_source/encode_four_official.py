"""Encode the test side only, preserving all historical caches and releases."""
from pathlib import Path
import numpy as np
from sparse_memory_encode import digest,encode
from e5_catalog_gpu import encode as joint

OUT=Path("outputs/v235_cold_expansion/official")
SOURCE=Path("outputs/v103_cross_swap/official")


def test():
    with np.load(SOURCE/"official_transport_map.npz") as m,np.load(SOURCE/"official_tokens.npz") as a:
        assert digest(SOURCE/"official_tokens.npz")==m["input_sha256"].item()
        x=a["reviews"][np.argsort(m["order"])]
        assert x.shape==(19858,5,208)
        return m["qids"],x


if __name__=="__main__":
    qids,x=test()
    OUT.mkdir(exist_ok=True)
    np.savez(OUT/"layout.npz",qids=qids)
    encode(x,OUT)
    joint(x,OUT)
    from colbert_encode import run
    run(x,OUT)

"""Build the local-only score replay artifact from frozen official inference inputs."""
from pathlib import Path
from argparse import ArgumentParser
import os
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from predict_mean import final_selection, sha256, EXPECTED_SHA256
import leaf384_submission as official
import leaf384_v649 as base
import leaf384_v649_guard as guard


def export(output):
    os.chdir(ROOT)
    if output.exists():
        raise FileExistsError(output)
    rows,qids,catalog,old,items,post,known,cached=official.inputs()
    p,price,live,seats=base.menus(old,items,post,known[items])
    with base.e5.complete.original.FileLock(str(base.e5.complete.original.ROOTX/'runner.lock'),timeout=90):
        gallery,available=guard.cached_gallery()
        if not available[p[live]].all():
            raise ValueError("Missing already-scored long document vectors")
        x=official.buyer_vectors(rows,cached)
    real,pseudo=base.e5.load_heads(x)
    short=np.load(base.c150.file(2))['v']
    common=base.c150.measure(x.mean(1),short,p)
    scale=base.c150.TAU*float(np.load(base.RESULT)['coefficient'])
    rates=[scale*(base.c150.measure(h,gallery,p)-common) for h in (real,pseudo)]
    adjustment=(rates[0]+rates[1])*.5
    with np.load(official.CACHE) as saved:
        np.testing.assert_array_equal(qids,saved['qids'])
        np.testing.assert_array_equal(final_selection(old,p,price,live,seats,adjustment),saved['top'][1])
    assert sha256(ROOT/'submission/v649_leaf384_mean/2024320335_final.csv')==EXPECTED_SHA256
    output.parent.mkdir(exist_ok=True,parents=True)
    bundles=dict(old=old.astype(np.int32),pool=p.astype(np.int32),price=price,live=live,
                 seats=seats.astype(np.uint8),adjustment=adjustment,
                 **{stem+'_sha256':sha256(ROOT/f'data/{stem}.json') for stem in ('catalog','test_queries')})
    with tempfile.NamedTemporaryFile(dir=output.parent,suffix=".npz",delete=False) as tmp:
        temporary=Path(tmp.name)
    try:
        np.savez_compressed(temporary,**bundles)
        os.replace(temporary,output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Local-only official inference artifact: {output}; SHA-256 {sha256(output)}")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"cache/report_final_replay/official_mean.npz")
    export(parser.parse_args().out.resolve())

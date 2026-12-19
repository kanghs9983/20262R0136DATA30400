"""Recompute v649 competition, protection, E5 residuals and the official mean CSV."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import numpy as np
from predict_mean import infer, sha256, EXPECTED_FILE, EXPECTED_SHA256
from check_submission import check

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MODEL = ASSETS / "model"
FEATURE_SHA = "5e54596ea1382d3497f45be266a8f088f0ddaa7dd13d6a6c3dfc990a7e9a1506"
OFFICIAL_SHA = "563bfc572ed4f486df67a3ca8b1531aeef2da52041927cc11ccf105093b29251"


def compete(items, raw, w):
    # outside_pressure.clear, all queries processed jointly.
    logits = raw.astype("d") * w[0] - w[1]
    a = np.exp(np.clip(logits, -30, 30))
    price = np.zeros_like(a)
    for _ in range(10):
        terms = a * np.exp(-price)
        offer = a / (1 + np.maximum(0., terms.sum(1, keepdims=True) - terms))
        total = np.bincount(items.ravel(), weights=offer.ravel(), minlength=50000)
        price = np.log1p(np.maximum(total[items] - offer, 0.))
    return logits - price


def protect(origin, proposed, known):
    overlap = origin[:, :, None] == proposed[:, None, :]
    left = ~known[origin] & ~overlap.any(2)
    right = ~known[proposed] & ~overlap.any(1)
    balanced = (left.sum(1) == right.sum(1))[:, None]
    old = origin.copy()
    old[left & balanced] = proposed[right & balanced]
    np.testing.assert_array_equal(old[known[origin]], origin[known[origin]])
    return old


def menus(upstream=False):
    with np.load(MODEL / "market.npz") as m, np.load(MODEL / "pre_competition.npz") as z:
        items, known = m["candidate"].astype(np.int32), m["known"]
        old = protect(m["origin"].astype(np.int32), m["proposed"].astype(np.int32), known)
        if upstream:
            from score_v649 import reconstruct
            from candidate_ranker import rebuild
            rebuilt, first = rebuild(known)
            np.testing.assert_array_equal(items, rebuilt)
            if not np.isfinite(first).all():
                raise ValueError("Invalid first listwise utility")
            # Later panel scores depend on historical fits. Rejoin them by exact pool order.
            items = rebuilt
            raw = reconstruct(known[items])
        else:
            raw = z["score"]
        score = compete(items, raw, m["w"])
    current = (items[:, :, None] == old[:, None, :]).any(2)
    indexed = known[items]
    locality = np.where(indexed, 2, np.where(current, 0, 1))
    ix = np.lexsort((-score, locality), axis=1)[:, :14]
    seats = (current & ~indexed).sum(1)
    allowed = np.take_along_axis(~indexed, ix, axis=1)
    live = (np.arange(14) < seats[:, None] + 4) & allowed & (seats[:, None] > 0)
    pool = np.take_along_axis(items, ix, axis=1)
    initial = np.where(live, np.take_along_axis(score, ix, axis=1), -np.inf)
    return dict(old=old, pool=pool, live=live, price=-np.sort(-initial, axis=1), seats=seats)


def measure(x, gallery, indices):
    chunks = []
    for start in range(0, len(x), 48):
        s = slice(start, start + 48)
        chunks.append(np.einsum("ij,ikj->ik", x[s], gallery[indices[s]]))
    return np.vstack(chunks)


def heads(features, weights, menu):
    from train_heads import configure, transform, MODES
    configure()
    with np.load(features, allow_pickle=False) as a:
        ids, x, short, long = (a[k] for k in ("ids", "buyer", "short", "long"))
    np.testing.assert_array_equal(ids, np.unique(menu["pool"][menu["live"]]))
    rows = np.full(50000, -1, dtype=np.int32)
    rows[ids] = np.arange(len(ids))
    positions = rows[menu["pool"]]
    positions[~menu["live"]] = 0
    scores = {"short": measure(x.mean(1), short, positions)}
    for mode in MODES:
        adapted = transform(x, weights / (mode + ".safetensors"))
        scores[mode] = measure(adapted, long, positions)
    for a in scores.values():
        a[~menu["live"]] = 0
    return scores


def run(args):
    with np.load(MODEL / "calibration.npz") as calibration:
        scale = float(calibration["scale"])
        hashes = {k: calibration[k] for k in calibration.files if k.endswith("_sha256")}
    for name in ("catalog", "test_queries"):
        if sha256(args.data / (name + ".json")) != hashes[name + "_sha256"].item():
            raise ValueError("Wrong course input: " + name)
    if args.action == "verify":
        if sha256(ASSETS / "official_mean.npz") != OFFICIAL_SHA:
            raise ValueError("Archive checksum mismatch")
        check(args.csv, args.data)
        if sha256(args.csv) != EXPECTED_SHA256:
            raise ValueError("Submission checksum mismatch")
        print("PASS official archive and CSV SHA-256", EXPECTED_SHA256)
        return
    menu = menus(args.upstream)
    if args.features:
        if sha256(args.features) != FEATURE_SHA and not args.reencoded:
            raise ValueError("Unexpected feature file. For local fresh encoding specify --reencoded")
        scores = heads(args.features, args.heads, menu)
    else:
        if args.heads != MODEL or args.reencoded:
            raise ValueError("Custom heads or re-encoding require --features")
        with np.load(MODEL / "channel_scores.npz") as f:
            scores = {k: f[k] for k in ("short", "real", "expanded")}
            np.testing.assert_array_equal(f["pool"], menu["pool"])
    gold, expanded = [scale * (scores[k] - scores["short"]) for k in ("real", "expanded")]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "recomputed.npz"
        np.savez(path, **menu, **hashes, adjustment=(gold + expanded) * .5)
        result = infer(args.data, path, args.out)
    check(result, args.data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inference", "verify"])
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--csv", type=Path, default=ROOT / "outputs" / "final" / EXPECTED_FILE)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "inference")
    parser.add_argument("--upstream", action="store_true", help="Recompute origin and cold adjustments")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--heads", type=Path, default=MODEL)
    parser.add_argument("--reencoded", action="store_true")
    run(parser.parse_args())

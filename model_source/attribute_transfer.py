"""Test a transferable C02 support model trained without v30 benchmark products."""

import json
import time
from pathlib import Path

import numpy as np
from lightgbm import LGBMRanker
from sklearn.model_selection import GroupKFold

from attribute_holdout import FIT, OUT as PROXY, SEED, split
from attribute_residual import recover
from lexical_residual import OUT as V31
from retrieval_audit import baseline, changes, describe, ranks_of

OUT = Path("outputs/v32_attribute_transfer")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ids, independent = split()
    mapping = {value: i for i, value in enumerate(ids)}
    with np.load(PROXY / "candidates.npz") as saved:
        if not np.array_equal(saved["qids"], [r["query_id"] for r in independent]):
            raise ValueError("Independent training cache has different product groups")
        fit_pool, attrs = saved["pool"][:FIT], saved["attrs"][:FIT]
    fit_gold = np.array([mapping[r["item_id"]] for r in independent[:FIT]])
    labels = fit_pool == fit_gold[:, None]
    use = labels.any(1)
    started = time.perf_counter()
    model = LGBMRanker(n_estimators=125, learning_rate=.055, num_leaves=23, min_child_samples=55,
                       n_jobs=4, random_state=SEED, verbosity=-1, deterministic=True,
                       lambdarank_truncation_level=12, force_col_wise=True)
    model.fit(attrs[use].reshape(-1, attrs.shape[-1]), labels[use].ravel().astype(np.int8),
              group=[attrs.shape[1]]*int(use.sum()))
    elapsed = time.perf_counter()-started
    model.booster_.save_model(str(OUT / "model.txt"))
    items, gold, qids, cases = baseline()
    if np.intersect1d(gold, fit_gold).size:
        raise ValueError("Transfer model used a v30 evaluation product")
    with np.load(V31 / "ranker_features.npz") as saved:
        pool = saved["pool"]
        features = saved["features"][..., -17:]
    if len(pool) != len(qids) or any(not np.isin(old, new).all() for old, new in zip(items, pool)):
        raise ValueError("Transfer evaluation needs the original candidate IDs in each query")
    started = time.perf_counter()
    scores = model.booster_.predict(features.reshape(-1, features.shape[-1]), raw_score=True).reshape(pool.shape)
    logs, selected = [], {"qids": qids}
    folds = list(GroupKFold(4).split(gold, groups=gold))
    for name, (known, anchor, prior) in cases.items():
        revised = recover(items, pool, features, scores, anchor, known, prior)
        before, rank = ranks_of(anchor, gold), ranks_of(revised, gold)
        key = "c02_transfer"
        row = describe(key, rank, 10, before, name, "validation", "python attribute_transfer.py",
                       candidate_hit=(pool == gold[:, None]).any(1) | (before <= 10))
        row.update(folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds],
                   train_seconds=elapsed, inference_seconds=time.perf_counter()-started,
                   swaps=int((anchor != revised).any(1).sum()))
        selected[f"{name}_before"] = before
        selected[f"{name}_{key}"] = rank
        logs.append(row)
        print(name, row["r10"], "new/lost", row["new_hits"], row["lost_hits"], "folds", row["folds"], flush=True)
    np.savez_compressed(OUT / "query_ranks.npz", **selected)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()

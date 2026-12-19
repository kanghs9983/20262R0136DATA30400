"""Learn the value of admitting a cross-encoder proposal and evicting an incumbent."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess

from lightgbm import LGBMClassifier
import numpy as np
from sklearn.model_selection import GroupKFold

from address_candidate_verifier import OUT as V98
from boundary_posterior import OUT as V72
from competitive_query_ensemble import normalize, ranked_probability, scatter
from expanded_candidate_union import append_errors
from full_slate_address_ranker import OUT as V93
from lexical_matching_eval import PARTITIONS, benchmark
from prepare_long_cross import OUT as V102
from retrieval_audit import changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v103_cross_swap")
COMMAND = "cache/context-env/Scripts/python.exe -B cross_swap_risk.py"


def scores(source, mapping):
    with np.load(source, allow_pickle=False) as cache:
        if cache["input_sha256"].item() != mapping["input_sha256"].item():
            raise ValueError("Cross scores do not match the candidate archive")
        raw = cache["scores"][np.argsort(mapping["held_order"])]
    if not np.array_equal(np.isfinite(raw), mapping["held_items"] >= 0):
        raise ValueError("Score layout has a different candidate mask")
    return raw


def standardized(raw, valid):
    n = valid.sum(1, keepdims=True).clip(min=1)
    mean = np.where(valid, raw, 0.).sum(1, keepdims=True) / n
    delta = np.where(valid, raw - mean, 0.)
    scale = np.maximum(np.sqrt((delta ** 2).sum(1, keepdims=True) / n), 1e-4)
    return np.where(valid, delta / scale, -np.inf)


def positions(items, ranked):
    order = np.broadcast_to(np.arange(1, ranked.shape[1] + 1), ranked.shape)
    return scatter(items, ranked, order, 0).astype(np.int16)


def cross_evidence(raw, eligible):
    use = eligible & np.isfinite(raw)
    selected = np.where(use, raw, -np.inf)
    rank = np.argsort(np.argsort(-selected, axis=1, kind="stable"), axis=1, kind="stable") + 1
    order = np.sort(selected, axis=1)
    cutoff = order[:, -10, None]
    margin = np.subtract(raw, cutoff, out=np.zeros_like(raw), where=use & np.isfinite(cutoff))
    return np.where(use, rank, 0), np.clip(margin, -12., 12.)


def feature_case(pool, raw, old89, old95, champion, address, known, early_items, early_scores,
                 late_items, late_scores, address_prob, historical_cross, ablation=False):
    pos89, pos95, pos68, pos_address = (positions(pool, x) for x in (old89, old95, champion, address))
    eligible = (pos89 > 0) | (pos95 > 0) | (pos68 > 0) | (pos_address > 0)
    if np.any(eligible & (pool < 0)):
        raise ValueError("A padded candidate was marked eligible")
    rank, margin = cross_evidence(raw, eligible)
    old_rank, old_margin = cross_evidence(historical_cross, np.isfinite(historical_cross))
    early = normalize(scatter(pool, early_items, early_scores))
    late = scatter(pool, late_items, ranked_probability(late_scores, .9))
    address_score = scatter(pool, address, address_prob)
    indexed = (pool >= 0) & known[pool.clip(min=0)]
    count = eligible.sum(1)

    def reciprocal(pos):
        return np.where(pos > 0, 1. / (pos + 2.), 0.)

    agreement = (pos89 > 0).astype(np.int32) + (pos68 > 0) + ((pos95 > 0) & (pos95 <= 10))
    x = [reciprocal(pos89), reciprocal(pos68), reciprocal(pos95), reciprocal(pos_address),
         agreement, indexed, reciprocal(old_rank), old_margin, np.log1p(100*early),
         np.log1p(100*late), np.log1p(100*address_score), np.broadcast_to(count[:, None], pool.shape)]
    if not ablation:
        x[6:6] = (reciprocal(rank), margin, np.where(eligible, raw, 0.))
    features = np.stack(x, axis=2, dtype=np.float32)
    features[~np.isfinite(features)] = 0.
    return {"features": features, "eligible": eligible, "agreement": agreement,
            "margin": margin, "v89": old89, "v95": old95[:, :10], "v68": champion}


def feature_cases(mapping, raw, qids, benchmark_data, ablation=False):
    pool = mapping["held_items"]
    cases = {}
    with ExitStack() as stack:
        v72, v93, v98, frozen = [
            stack.enter_context(np.load(path, allow_pickle=False))
            for path in (V72 / "predictions.npz", V93 / "predictions.npz",
                         V98 / "predictions.npz", V98 / "frozen_text.npz")
        ]
        if any(not np.array_equal(source["qids"], qids) for source in (v72, v93, v98, frozen)):
            raise ValueError("Different validation query order in candidate evidence")
        historical_cross = scatter(pool, frozen["items"], frozen["scores"], -np.inf)
        for view in PARTITIONS:
            old89, old95, champion, address = (mapping[f"{view}_{k}"] for k in ("v89", "v95", "v68", "address"))
            if not np.array_equal(address, v98[f"{view}_items"]):
                raise ValueError("Address score columns are not aligned with candidate IDs")
            cases[view] = feature_case(
                pool, raw, old89, old95, champion, address, benchmark_data[f"{view}_known"],
                v72[f"{view}_pool"], v72[f"{view}_scores"],
                v93[f"{view}_expanded_slate_pool"], v93[f"{view}_expanded_slate_scores"],
                v98[f"{view}_probabilities"], historical_cross, ablation,
            )
    return cases


def train(cases, pool, gold, fit, held):
    fit_products = ~np.isin(pool[fit], gold[held])
    examples, outcomes, weights = [], [], []
    for case in cases.values():
        mask = case["eligible"][fit] & fit_products
        y = pool[fit] == gold[fit, None]
        w = np.broadcast_to(32. / mask.sum(1, keepdims=True).clip(min=1), mask.shape)
        examples.append(case["features"][fit][mask])
        outcomes.append(y[mask])
        weights.append(w[mask])
    model = LGBMClassifier(n_estimators=175, learning_rate=.045, num_leaves=15,
                           min_child_samples=95, reg_lambda=15., max_bin=95, n_jobs=6,
                           verbosity=-1, deterministic=True, force_col_wise=True, random_state=103)
    return model.fit(np.concatenate(examples), np.concatenate(outcomes),
                     sample_weight=np.concatenate(weights)).booster_


def choose(case, pool, p, base, protect_consensus, ablation=False):
    member = pool[..., None] == base[:, None, :]
    outside = ~member.any(2) & case["eligible"]
    dropping = member[:, :, 5:].argmax(1)
    can_drop = member[:, :, 5:].any(1)
    if protect_consensus:
        can_drop &= np.take_along_axis(case["agreement"], dropping, axis=1) < 3
    old = np.take_along_axis(p, dropping, axis=1)[:, None]
    new = p[..., None]
    gap = new - old
    margin = case["margin"]
    old_margin = np.take_along_axis(margin, dropping, axis=1)[:, None]
    eligible = outside[..., None] & can_drop[:, None] & (gap > .008) & (new > 1.35 * old)
    if not ablation:
        eligible &= margin[..., None] > old_margin
    value = np.where(eligible, gap, -np.inf).reshape(len(pool), -1)
    add, drop = np.divmod(np.argmax(value, axis=1), 5)
    rows = np.arange(len(pool))
    q = rows[eligible[rows, add, drop]]
    result = base.copy()
    result[q, 5 + drop[q]] = pool[q, add[q]]
    if not np.array_equal(result[:, :5], base[:, :5]):
        raise ValueError("A swap changed a protected position")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuation", type=Path, help="Use v104 scores under the same adjacent-slot experiment")
    parser.add_argument("--ablation", action="store_true", help="Remove v102 text scores and their swap veto")
    parser.add_argument("--blend-with-v102", action="store_true", help="Average per-query standardized text scores")
    args = parser.parse_args()
    if args.ablation and args.continuation:
        parser.error("Select either the v102 ablation or v104 continuation")
    if args.blend_with_v102 and not args.continuation:
        parser.error("--blend-with-v102 requires --continuation")
    out = OUT if args.continuation is None else args.continuation.parent
    tag = "v103" if args.continuation is None else "v104"
    if args.ablation:
        out, tag = out / "ablation", "v103_no_v102"
    if args.blend_with_v102:
        out, tag = out / "blend", "v104_blend"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(V102 / "mapping.npz", allow_pickle=False) as cache:
        mapping = dict(cache)
    gold, qids, benchmark_data = benchmark()
    pool = mapping["held_items"]
    if not np.array_equal(gold, mapping["gold"]) or not np.array_equal(qids, mapping["qids"]):
        raise ValueError("Query or target order changed")
    raw = scores(args.continuation or V102 / "held_scores.npz", mapping)
    if args.blend_with_v102:
        original = scores(V102 / "held_scores.npz", mapping)
        raw = .5 * (standardized(original, pool >= 0) + standardized(raw, pool >= 0))
    cases = feature_cases(mapping, raw, qids, benchmark_data, args.ablation)
    probability = {view: np.zeros(pool.shape, np.float32) for view in PARTITIONS}
    folds = list(GroupKFold(4).split(gold, groups=gold))
    for i, (fit, held) in enumerate(folds, 1):
        model = train(cases, pool, gold, fit, held)
        for view, case in cases.items():
            feature = case["features"][held]
            p = model.predict(feature.reshape(-1, feature.shape[-1]), num_threads=6).reshape(feature.shape[:2])
            probability[view][held] = np.where(case["eligible"][held], p, 0.)
        print(tag, "held product fold", i, "complete", flush=True)
    git_commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", Path(__file__).name],
                                        text=True).strip()
    all_changes, metrics, predictions = [], [], {"qids": qids}
    for view, case in cases.items():
        parents = {name: ranks_of(case[name], gold) for name in ("v68", "v89", "v95")}
        cover = ((pool == gold[:, None]) & case["eligible"]).any(1)
        for anchor in ("v89", "v95"):
            before = parents[anchor]
            for rule in ("relative_gain", "protect_consensus"):
                key = f"{tag}_cross_swap_{anchor}_{rule}"
                result = choose(case, pool, probability[view], case[anchor],
                                rule == "protect_consensus", args.ablation)
                rank = ranks_of(result, gold)
                record = describe(key, rank, 10, before, view, "cached_oof_product_cross_fit", COMMAND,
                                  candidate_hit=cover)
                recovery = (rank <= 10) & np.logical_and.reduce([r > 10 for r in parents.values()])
                record.update(baseline_version=anchor, git_commit=git_commit,
                              unique_recovery=int(recovery.sum()), oracle=float(cover.mean()),
                              changed_queries=int(np.count_nonzero((result != case[anchor]).any(1))),
                              delta_hits_vs_v68=changes(rank, parents["v68"])["delta_hits"],
                              delta_hits_vs_v89=changes(rank, parents["v89"])["delta_hits"],
                              delta_hits_vs_v95=changes(rank, parents["v95"])["delta_hits"],
                              folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                print(view, key, f"{record['r10']:.5f}", "new/lost", record["new_hits"], record["lost_hits"],
                      "net", record["delta_hits"], "vs v95", record["delta_hits_vs_v95"], flush=True)
                metrics.append(record)
                all_changes.append((key, view, qids, before, rank))
                predictions[f"{view}_{key}"] = result
        predictions[f"{view}_probability"] = probability[view]
    if args.continuation:
        for record in metrics:
            record["reproduce"] += f" --continuation {args.continuation}"
            if args.blend_with_v102:
                record["reproduce"] += " --blend-with-v102"
    if args.ablation:
        for record in metrics:
            record["reproduce"] += " --ablation"
    np.savez_compressed(out / "swap_predictions.npz", pool=pool, **predictions)
    (out / "swap_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    append_errors(all_changes)
    update_experiments(metrics)


if __name__ == "__main__":
    main()

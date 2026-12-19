"""Prepare anonymous candidate scores and evaluate predictions from a Colab run."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from audit_ranker import validation_inputs
from check_submission import check
from cold_cutoff import cutoff_swap, evidence
from cold_ranking import normalized
from evidence_cross_encoder import OUT as CROSS, anchors_for_validation, compare, test_inputs
from main import submit
from metadata_allocation import DATA, V04
from spec_conflicts import OUT as SPEC


OUT = Path("outputs/colab_numeric_rank")
PARTITIONS = ("main", "alternate")
SUBMISSION = Path("submission/v30_candidate_set/2024320335_final.csv")
WEIGHT, MARGIN = .75, .18


def packed_positions(selected):
    lengths = selected.sum(1)
    positions = np.argsort(~selected, axis=1, kind="stable")[:, :lengths.max()]
    valid = np.arange(positions.shape[1])[None] < lengths[:, None]
    return positions, valid


def pack_features(stage, items, qids, selected, cross):
    positions, valid = packed_positions(selected)
    rows = np.arange(len(items))[:, None]
    original, rivals, extra = evidence(stage, items, qids)
    blocks = [original[rows, positions, :30], rivals[rows, positions]]
    blocks.extend(x[rows, positions, :8] for x in extra)
    del original, rivals, extra
    with np.load(SPEC / f"{stage}_variant_signals.npz") as saved:
        if (not np.array_equal(saved["items"], items)
                or (stage == "test" and not np.array_equal(saved["qids"], qids))):
            raise ValueError("The numeric specification signals use a different shortlist")
        blocks.append(saved["signals"][rows, positions])
    blocks.append(cross[rows, positions, None])
    features = np.concatenate(blocks, axis=-1, dtype=np.float32)
    features = np.where(np.isfinite(features), features.clip(-10000., 10000.), np.nan)
    features[~valid] = np.nan
    return features.astype(np.float16), items[rows, positions], valid


def prepare(items, gold, selected, cross, cases, path):
    with np.load(V04 / "valid_features.npz") as saved:
        qids = saved["query_ids"]
    features, packed_items, valid = pack_features("valid", items, qids, selected, cross)
    eligible = np.stack([valid & ~cases[name][0][packed_items] for name in PARTITIONS])
    slots = np.stack([(~cases[name][0][cases[name][1]]).sum(1) for name in PARTITIONS])
    folds = np.empty(len(gold), dtype=np.int8)
    for number, (_, held) in enumerate(GroupKFold(4).split(gold, groups=gold)):
        folds[held] = number
    core_slots = np.stack([(~cases[name][0][cases[name][1][:, :5]]).sum(1) for name in PARTITIONS])
    core = np.stack([eligible[i] & (packed_items[..., None] == cases[name][1][:, None, :5]).any(2)
                     for i, name in enumerate(PARTITIONS)])
    missed_core = np.stack([~(cases[name][1][:, :5] == gold[:, None]).any(1) for name in PARTITIONS])
    np.savez_compressed(path, features=features, eligible=eligible,
                        target=(packed_items == gold[:, None]) & valid, slots=slots, folds=folds,
                        core=core, core_slots=core_slots, missed_core=missed_core)
    print(f"Prepared {len(gold):,} queries, {int(valid.sum()):,} pairs, {features.shape[-1]} numeric features", flush=True)


def unpack_scores(items, selected, result):
    positions, valid = packed_positions(selected)
    if result.shape != positions.shape or not np.isfinite(result[valid]).all():
        raise ValueError("Colab predictions have the wrong score shape or invalid values")
    expanded = np.full(items.shape, -20., dtype=np.float32)
    np.put_along_axis(expanded, positions, np.where(valid, result, -20.), axis=1)
    return expanded


def evaluate(items, gold, selected, cases, prediction):
    with np.load(prediction) as saved:
        predictions = {name: unpack_scores(items, selected, saved[name]) for name in PARTITIONS}
        linear = unpack_scores(items, selected, saved["logistic"])
    print("Colab contextual ranker", flush=True)
    compare(items, gold, cases, selected, predictions, OUT / "metrics.json")
    print("Colab logistic control", flush=True)
    compare(items, gold, cases, selected, linear, OUT / "logistic_metrics.json")


def evaluate_top_five(items, gold, selected, cases, prediction):
    full_report = {}
    folds = list(GroupKFold(4).split(gold, groups=gold))
    with np.load(prediction) as saved:
        for key, keep in (("top_five", 0), ("recovery", 5), ("cascade", 5)):
            raw = {name: unpack_scores(items, selected, saved[key][i]) for i, name in enumerate(PARTITIONS)}
            full_report[key] = {}
            for name, (known, anchor, merit) in cases.items():
                report = full_report[key][name] = {}
                before = (anchor == gold[:, None]).any(1)
                before_five = (anchor[:, :5] == gold[:, None]).any(1)
                protected = anchor[:, :keep].copy()
                if key == "cascade":
                    i = PARTITIONS.index(name)
                    from_model = unpack_scores(items, selected, saved["learned_core"][i]) > .5
                    head = unpack_scores(items, selected, saved["top_five"][i])
                    head_order = np.argsort(-np.where(from_model, head, -np.inf), axis=1, kind="stable")
                    slots_in_core = ~known[protected]
                    if not np.array_equal(from_model.sum(1), slots_in_core.sum(1)):
                        raise ValueError("The learned core must fill the same number of unindexed slots")
                    q, position = np.nonzero(slots_in_core)
                    protected[q, position] = items[q, head_order[q, slots_in_core.cumsum(1)[q, position]-1]]
                allowed = selected & ~known[items]
                allowed &= ~(items[:, :, None] == protected[:, None, :]).any(2)
                model = normalized(items, raw[name], allowed)
                available = ~known[anchor[:, keep:]]
                rows, cols = np.nonzero(available)
                ranks = available.cumsum(1)[rows, cols]-1
                if np.any(allowed.sum(1) < available.sum(1)):
                    raise ValueError("The reranking pool must contain the unindexed incumbents")
                for weight in (.50, WEIGHT, 1.):
                    blended = np.where(allowed, (1-weight)*merit+weight*model, -np.inf)
                    order = np.argsort(-blended, axis=1, kind="stable")
                    output = anchor.copy()
                    output[:, :keep] = protected
                    output[rows, keep+cols] = items[rows, order[rows, ranks]]
                    hit = (output == gold[:, None]).any(1)
                    first_five = (output[:, :5] == gold[:, None]).any(1)
                    report[str(weight)] = {"hits": int(hit.sum()), "delta": int(hit.sum()-before.sum()),
                        "gained": int((hit & ~before).sum()), "lost": int((before & ~hit).sum()),
                        "hits_at_5": int(first_five.sum()), "v29_hits_at_5": int(before_five.sum()),
                        "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds]}
                print(key, name, "full reranking", report, flush=True)
            if key != "cascade":
                compare(items, gold, cases, selected, raw, OUT / f"{key}_metrics.json", keep_first=keep)
    (OUT / "top_five_full_metrics.json").write_text(json.dumps(full_report, indent=2)+"\n", encoding="utf8")


def test_payload(prediction=None):
    ids, items, qids, known, merit, anchor = test_inputs()
    with np.load(CROSS / "test_scores.npz") as saved:
        if not np.array_equal(items, saved["items"]) or not np.array_equal(qids, saved["qids"]):
            raise ValueError("Test cross-encoder scores are misaligned")
        selected, cross = saved["selected"], saved["scores"]
    if selected.shape != items.shape or np.any(selected & known[items]):
        raise ValueError("The test mask must contain only unindexed candidates")
    if prediction is None:
        features, _, eligible = pack_features("test", items, qids, selected, cross)
        np.savez_compressed(OUT / "test_numeric_features.npz", features=features, eligible=eligible)
        print(f"Prepared {len(items):,} test queries, {eligible.sum():,} pairs", flush=True)
        return
    with np.load(prediction) as saved:
        raw = unpack_scores(items, selected, saved["scores"])
    blend = np.where(selected, (1-WEIGHT)*merit+WEIGHT*normalized(items, raw, selected), -1e4)
    result = cutoff_swap(items, known, anchor, blend, MARGIN, 1)
    if not np.array_equal(known[result], known[anchor]):
        raise ValueError("The candidate-set reranker must preserve indexed slots")
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[result])
    check(SUBMISSION, DATA)
    print(f"Updated {(result != anchor).any(1).sum():,} queries", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", type=Path)
    mode.add_argument("--evaluate-top-five", type=Path)
    mode.add_argument("--prepare-test", action="store_true")
    mode.add_argument("--export-test", type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.prepare_test or args.export_test:
        test_payload(args.export_test)
        return
    items, gold, _ = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(CROSS / "valid_scores.npz") as saved:
        if not np.array_equal(items, saved["items"]) or not np.array_equal(gold, saved["gold"]):
            raise ValueError("Cross-encoder scores are misaligned")
        selected, cross = saved["selected"], saved["scores"]
    cases = dict(anchors_for_validation(items, gold))
    if args.evaluate:
        evaluate(items, gold, selected, cases, args.evaluate)
    elif args.evaluate_top_five:
        evaluate_top_five(items, gold, selected, cases, args.evaluate_top_five)
    else:
        prepare(items, gold, selected, cross, cases, OUT / "numeric_features.npz")


if __name__ == "__main__":
    main()

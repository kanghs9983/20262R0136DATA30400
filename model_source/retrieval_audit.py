"""Measure retrieval complementarity and diagnose errors on v30's existing split."""

import csv
import json
from pathlib import Path

import numpy as np

from lexical_residual import DATA, OUT, WIDTH

CUTOFFS = (1, 5, 10, 20, 50, 100, 200, 300)
PARTITIONS = ("main", "alternate")
V04 = Path("outputs/v04")
FUSION_WEIGHTS = {"ltr_original": 2., "ltr_review_top2": 1., "bm25_fields": 1.,
                  "rare_exact": .65, "char_wb_34": .8, "char_review_weighted": .55}
LOG = Path("outputs/experiments.csv")
ERRORS = Path("outputs/error_analysis.csv")


def baseline():
    path = OUT / "v30_validation.npz"
    if path.exists():
        with np.load(path) as saved:
            cases = {name: tuple(saved[f"{name}_{suffix}"] for suffix in ("known", "ids", "score"))
                     for name in PARTITIONS}
            return saved["items"], saved["gold"], saved["qids"], cases
    from audit_ranker import validation_inputs
    from cold_cutoff import cutoff_swap
    from cold_ranking import normalized
    from evidence_cross_encoder import OUT as CROSS, anchors_for_validation
    from prepare_colab_reranker import MARGIN, OUT as COLAB, WEIGHT, unpack_scores

    items, gold, _ = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as data:
        qids = data["query_ids"]
    with np.load(CROSS / "valid_scores.npz") as data:
        if not np.array_equal(data["items"], items) or not np.array_equal(data["gold"], gold):
            raise ValueError("The cross-encoder cache uses another validation split")
        selected = data["selected"]
    cases = {}
    with np.load(COLAB / "colab_scores.npz") as data:
        for name, (known, anchor, merit) in anchors_for_validation(items, gold):
            eligible = selected & ~known[items]
            raw = unpack_scores(items, selected, data[name])
            score = np.where(eligible, (1-WEIGHT)*merit+WEIGHT*normalized(items, raw, eligible), -1e4)
            result = cutoff_swap(items, known, anchor, score, MARGIN, 1)
            if ((result == gold[:, None]).any(1)).sum() != {"main": 3229, "alternate": 3217}[name]:
                raise ValueError(f"Cannot reproduce v30 {name}")
            cases[name] = (known, result, score)
    arrays = {f"{name}_{key}": array for name, values in cases.items()
              for key, array in zip(("known", "ids", "score"), values)}
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, items=items, gold=gold, qids=qids, **arrays)
    path.with_suffix(".tmp").replace(path)
    return items, gold, qids, cases


def ranks_of(ranking, gold):
    match = ranking == gold[:, None]
    return np.where(match.any(1), match.argmax(1)+1, np.iinfo(np.int32).max)


def metrics(rank, width):
    hit = rank <= width
    return {"recall": {str(k): float((rank <= k).mean()) if k <= width else None for k in CUTOFFS},
            f"mrr_at_{width}": float(np.where(hit, 1/rank, 0).mean()),
            "ndcg_at_10": float(np.where(rank <= 10, 1/np.log2(rank+1.), 0).mean()),
            "candidate_generation_failures": int((~hit).sum()),
            "reranking_failures": int((hit & (rank > 10)).sum())}


def retrieve_paths(qids):
    result = {}
    catalog_key = None
    for path in sorted(OUT.glob("*.npz")):
        if path.stem in {"fusion", "v30_validation", "expanded_cross", "cross_coverage_query_ranks",
                         "maxsim_features", "maxsim_query_ranks", "ranker_features", "ranker_oof"}:
            continue
        with np.load(path, allow_pickle=False) as saved:
            if "rank" not in saved:
                continue
            key = saved["catalog_key"].item()
            if (catalog_key is not None and key != catalog_key) or not np.array_equal(saved["qids"], qids):
                raise ValueError(f"Catalog or query order differs in {path.name}")
            catalog_key = key
            result[path.stem] = (saved["rank"], saved["scores"], float(saved["seconds"]))
    return result


def fuse(sources, scheme, constant=30):
    names = list(FUSION_WEIGHTS)
    weights = np.array(list(FUSION_WEIGHTS.values()))
    ranked = [sources[name][0] for name in names]
    scores = [sources[name][1] for name in names]
    combined = np.empty((len(ranked[0]), WIDTH), dtype=np.int32)
    for row in range(len(combined)):
        candidates = np.stack([r[row] for r in ranked])
        if scheme == "quota":
            choices = candidates.T.ravel()
            _, first = np.unique(choices, return_index=True)
            combined[row] = choices[np.sort(first)[:WIDTH]]
            continue
        unique, mapping = np.unique(candidates, return_inverse=True)
        if scheme == "normalized":
            values = np.stack([s[row] for s in scores])
            span = np.maximum(values[:, :1]-values[:, -1:], 1e-8)
            votes = (values-values[:, -1:])/span * weights[:, None]
        else:
            votes = np.broadcast_to(1/(constant+np.arange(1, WIDTH+1)), candidates.shape)
            if scheme == "weighted":
                votes = votes*weights[:, None]
        merged = np.bincount(mapping.ravel(), votes.ravel())
        combined[row] = unique[np.lexsort((unique, -merged))[:WIDTH]]
    return combined


def retain_shortlist(original, fused):
    """Keep the entire v04 pool and fill remaining capacity with full-catalog proposals."""
    result = np.empty_like(fused)
    for row, (previous, ranked) in enumerate(zip(original, fused)):
        new = ~np.isin(ranked, previous)
        include = ~new | (new.cumsum() <= WIDTH-len(previous))
        accepted = ranked[include]
        result[row] = np.concatenate((accepted, previous[~np.isin(previous, accepted)]))
    return result


def changes(ranks, base_ranks):
    hit, base_hit = ranks <= 10, base_ranks <= 10
    new, lost = hit & ~base_hit, base_hit & ~hit
    return {"new_hits": int(new.sum()), "lost_hits": int(lost.sum()),
            "delta_hits": int(new.sum()-lost.sum()), "delta_r10": float(hit.mean()-base_hit.mean())}


def update_experiments(new_rows):
    existing = []
    if LOG.exists():
        with LOG.open(newline="", encoding="utf-8-sig") as stream:
            existing = list(csv.DictReader(stream))
    keys = {(r["experiment"], r["partition"]) for r in new_rows}
    rows = [r for r in existing if (r["experiment"], r.get("partition", "")) not in keys]
    rows += new_rows
    headers = list(dict.fromkeys(key for row in rows for key in row if key is not None))
    with LOG.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    LOG.with_suffix(".tmp").replace(LOG)


def describe(experiment, rank, width, base_ranks, partition, status, command, seconds=None,
             candidate_hit=None):
    data = metrics(rank, width) | changes(rank, base_ranks)
    if candidate_hit is not None:
        data["candidate_generation_failures"] = int((~candidate_hit).sum())
        data["reranking_failures"] = int((candidate_hit & (rank > 10)).sum())
    return {"experiment": experiment, "partition": partition, "method": experiment,
            **{f"r{k}": value for k, value in data["recall"].items()},
            **{key: value for key, value in data.items() if key != "recall"},
            "retrieval_seconds": seconds, "status": status, "reproduce": command}


def diagnose(items, gold, qids, cases, sources, summaries):
    from attribute_ranker import product_evidence, review_evidence
    from main import records

    catalog = records(DATA / "catalog.json")
    queries = {row["query_id"]: row for row in records(DATA / "train_gold.json")}
    candidate_hit = (items == gold[:, None]).any(1)
    individual = ranks_of(sources["bm25_review_max"][0], gold)
    joined = ranks_of(sources["bm25_fields"][0], gold)
    clue = (individual <= 20) & (joined > 100)
    attributes = {}
    from functools import lru_cache
    product = lru_cache(maxsize=10000)(lambda i: product_evidence(catalog[i]))
    for partition, (_, anchor, _) in cases.items():
        attr = np.zeros(len(gold), dtype=bool)
        v30 = ranks_of(anchor, gold)
        for row in np.flatnonzero(v30 > 10):
            target = product(gold[row])
            _, _, _, _, review_units, review_codes, review_colors = review_evidence(queries[qids[row]])
            for item in anchor[row]:
                other = product(item)
                if len(target[0] & other[0])/max(1, len(target[0] | other[0])) < .45:
                    continue
                matching_unit = any(bool(target[4][unit] & review_units[unit]) and not target[4][unit] & other[4][unit]
                                    for unit in target[4].keys() & other[4].keys() & review_units.keys())
                code = bool(target[5] & review_codes and other[5] and not target[5] & other[5])
                color = bool(target[6] & review_colors and other[6] and not target[6] & other[6])
                if matching_unit or code or color:
                    attr[row] = True
                    break
        summaries[partition] = {"candidate_generation_failures": int(((v30 > 10) & ~candidate_hit).sum()),
                                "reranking_failures": int(((v30 > 10) & candidate_hit).sum()),
                                "attribute_confusion_proxy": int(attr.sum()),
                                "review_clue_miss_proxy": int((clue & (v30 > 10)).sum())}
        attributes[partition] = attr
    return candidate_hit, clue, attributes


def main():
    items, gold, qids, cases = baseline()
    sources = retrieve_paths(qids)
    missing = FUSION_WEIGHTS.keys()-sources.keys()
    if missing:
        raise ValueError(f"Finish the retrieval caches before fusion: {sorted(missing)}")
    report = {}
    rankings = {name: ranks_of(raw, gold) for name, (raw, _, _) in sources.items()}
    destination = OUT / "fusion.npz"
    if destination.exists():
        with np.load(destination) as saved:
            if not np.array_equal(qids, saved["qids"]):
                raise ValueError("Fusion cache uses other query IDs")
            fused = {key: saved[key] for key in saved.files if key != "qids"}
    else:
        fused = {}
        for scheme, constant in (("rrf", 10), ("rrf", 30), ("rrf", 60), ("weighted", 30),
                                 ("normalized", 30), ("quota", 30)):
            fused[f"{scheme}_{constant}"] = fuse(sources, scheme, constant)
        fused["retained_300"] = retain_shortlist(items, fused["weighted_30"])
        with destination.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, qids=qids, **fused)
        destination.with_suffix(".tmp").replace(destination)
    rankings.update({name: ranks_of(ranked, gold) for name, ranked in fused.items()})
    original_hit = (items == gold[:, None]).any(1)
    for width in (50, 100, 200, 300):
        sources_hit = np.stack([rankings[name] <= width for name in FUSION_WEIGHTS])
        count = sources_hit.sum(0)
        hits = count > 0
        report.setdefault("uncompressed_union", {})[width] = {
            "recall": float(hits.mean()),
            "with_original_shortlist": float((hits | original_hit).mean()),
            "rescued_outside_original": int((hits & ~original_hit).sum()),
            "unique_outside_original": {name: int((got & (count == 1) & ~original_hit).sum())
                                        for name, got in zip(FUSION_WEIGHTS, sources_hit)},
            "missed_by_compressed_rrf": int((hits & (rankings["weighted_30"] > width)).sum())}
    differences = {}
    in_original, clue, attributes = diagnose(items, gold, qids, cases, sources, differences)
    report["v30_failure_breakdown"] = differences
    report["original_candidate_count"] = items.shape[1]
    report["original_candidate_recall"] = float(in_original.mean())
    logs = []
    extra_ranks = {}
    for filename in ("cross_coverage_query_ranks.npz", "maxsim_query_ranks.npz"):
        path = OUT / filename
        if not path.exists():
            continue
        with np.load(path) as saved:
            if not np.array_equal(qids, saved["qids"]):
                raise ValueError(f"{filename} uses other validation queries")
            extra_ranks.update({key: saved[key] for key in saved.files
                                if key != "qids" and not key.endswith("_baseline")})
    with ERRORS.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("experiment", "partition", "query_id", "v30_hit", "experiment_hit",
                         "new_hit", "lost_hit", "outside_v30_shortlist", "v30_reranking_failure",
                         "attribute_confusion_proxy", "review_clue_miss_proxy", "experiment_gold_rank"))
        for partition, (_, anchor, _) in cases.items():
            base_ranks = ranks_of(anchor, gold)
            base_hit = base_ranks <= 10
            rankings["v30_reconstructed"] = base_ranks
            extra = {key.removeprefix(partition+"_"): ranks for key, ranks in extra_ranks.items()
                     if key.startswith(partition+"_")}
            for name, rank in (rankings | extra).items():
                width = 10 if name == "v30_reconstructed" or name in extra else WIDTH
                if name not in extra:
                    logs.append(describe(name, rank, width, base_ranks, partition, "diagnostic",
                                         "python lexical_residual.py && python retrieval_audit.py",
                                         seconds=sources[name][2] if name in sources else None,
                                         candidate_hit=(in_original | base_hit) if name == "v30_reconstructed" else None))
                hit = rank <= 10
                writer.writerows(zip((name,)*len(qids), (partition,)*len(qids), qids,
                                     base_hit.astype(int), hit.astype(int),
                                     (hit & ~base_hit).astype(int), (base_hit & ~hit).astype(int),
                                     ((~base_hit) & ~in_original).astype(int),
                                     ((~base_hit) & in_original).astype(int), attributes[partition].astype(int),
                                     (clue & ~base_hit).astype(int),
                                     np.where(rank <= width, rank.astype(object), "")))
    ERRORS.with_suffix(".tmp").replace(ERRORS)
    update_experiments(logs)
    report["methods"] = logs
    (OUT / "audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print("v30 failures", differences, flush=True)
    print("Uncompressed union", report["uncompressed_union"], flush=True)
    for name in ("bm25_original", "bm25_fields", "rare_exact", "char_wb_34",
                 "char_review_weighted", "ltr_original", "weighted_30", "quota_30", "retained_300"):
        r = rankings[name]
        print(name, [int((r <= k).sum()) for k in (10, 100, 200, 300)], flush=True)


if __name__ == "__main__":
    main()

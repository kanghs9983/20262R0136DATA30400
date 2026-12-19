"""Shared validation for new lexical evidence against the frozen v33 top ten."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from gpu_boundary import anchors
from indexed_phrase_residual import OUT as INDEXED, ref_logits
from lexical_residual import OUT as V31
from retrieval_audit import ERRORS, baseline, changes, describe, metrics, ranks_of, update_experiments

AUDIT = Path("outputs/v38_lexical_translation")
PARTITIONS = ("main", "alternate")


def benchmark():
    AUDIT.mkdir(parents=True, exist_ok=True)
    path = AUDIT / "benchmark.npz"
    original, gold, qids, cases = baseline()
    with np.load(V31 / "fusion.npz") as saved:
        if not np.array_equal(qids, saved["qids"]):
            raise ValueError("Retained candidates use other query IDs")
        retained = saved["retained_300"]
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(qids, saved["qids"]) or not np.array_equal(gold, saved["gold"]):
                raise ValueError("Lexical benchmark cache uses another split")
            return gold, qids, {key: saved[key] for key in saved.files if key not in {"gold", "qids"}}

    _, _, _, frozen = anchors()
    data = {"original": original, "retained": retained}
    with np.load(INDEXED / "features.npz") as indexed:
        if not np.array_equal(qids, indexed["qids"]):
            raise ValueError("Indexed phrase cache uses other query IDs")
        for name, (anchor, known, _) in frozen.items():
            _, _, old_score = cases[name]
            reference, ends, base, paired = (indexed[f"{name}_{key}"] for key in ("pool", "ends", "base", "paired"))
            ref_score = (ref_logits(base) + ref_logits(paired)) / 2
            actual_rank = np.full(len(gold), np.iinfo(np.int32).max, np.int32)
            audit_order = np.empty_like(retained)
            pool_prior = np.full(retained.shape, -np.inf, np.float32)
            for q, (start, stop) in enumerate(zip(ends[:-1], ends[1:])):
                # Stage membership follows the actual candidate inputs of each v33 exchange.
                indexed_ids = reference[start:stop]
                cold = (old_score[q] > -1000) & ~known[original[q]]
                if known[gold[q]]:
                    order = indexed_ids[np.argsort(-ref_score[start:stop], kind="stable")]
                else:
                    order = original[q, cold][np.argsort(-old_score[q, cold], kind="stable")]
                match = np.flatnonzero(order == gold[q])
                if len(match):
                    actual_rank[q] = match[0] + 1
                audit_order[q] = np.r_[anchor[q], retained[q, ~np.isin(retained[q], anchor[q])]][:300]
                left, right = np.nonzero(retained[q, :, None] == original[q, None, :])
                valid = cold[right]
                pool_prior[q, left[valid]] = old_score[q, right[valid]]
                left, right = np.nonzero(retained[q, :, None] == indexed_ids[None, :])
                pool_prior[q, left] = ref_score[start + right]
            for key, value in (("anchor", anchor), ("known", known), ("audit_order", audit_order),
                               ("actual_stage_rank", actual_rank), ("prior", pool_prior)):
                data[f"{name}_{key}"] = value
    np.savez_compressed(path, gold=gold, qids=qids, **data)
    return gold, qids, data


def buckets(rank):
    bounds = (0, 10, 20, 50, 100, 300)
    labels = ("1–10", "11–20", "21–50", "51–100", "101–300", "outside")
    return dict(zip(labels, [int(((rank > a) & (rank <= b)).sum()) for a, b in zip(bounds, bounds[1:])]
                    + [int((rank > 300).sum())]))


def audit():
    gold, qids, cached = benchmark()
    config = json.loads(Path("outputs/best_config.json").read_text(encoding="utf-8"))
    while config["version"] != "v33_indexed_attributes" and "previous_best" in config:
        config = config["previous_best"]
    if config["version"] != "v33_indexed_attributes":
        raise ValueError("The archived v33 submission configuration is missing")
    with Path(config["submission"]).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != config["sha256"]["submission"]:
            raise ValueError("The v33 submission checksum changed")
    result = {"queries": len(qids), "shared_query_ids": len(np.unique(qids)),
              "ranking": "actual v33 top ten followed by v31 retained candidates in their saved order, capped at 300",
              "actual_stage_rank": "separate indexed phrase and unindexed v30 score order before exchange guards",
              "raw_retained_oracle": {k: float((ranks_of(cached["retained"], gold) <= int(k)).mean())
                                      for k in ("100", "200", "300")}}
    entries = []
    for name in PARTITIONS:
        anchor = cached[f"{name}_anchor"]
        miss = ranks_of(anchor, gold) > 10
        rank = ranks_of(cached[f"{name}_audit_order"], gold)
        group = cached[f"{name}_known"][gold]
        original = ranks_of(cached["original"], gold) <= cached["original"].shape[1]
        actual_rank = cached[f"{name}_actual_stage_rank"]
        result[name] = {}
        for key, mask in (("all", miss), ("indexed", miss & group), ("unindexed", miss & ~group)):
            result[name][key] = {"misses": int(mask.sum()), "extended_rank": buckets(rank[mask]),
                                 "actual_stage_rank": buckets(actual_rank[mask]),
                                 "original_pool_hits": int((mask & original).sum())}
        stage_hit = (actual_rank <= 300) | ~miss
        anchor_rank = ranks_of(anchor, gold)
        record = describe("v38_p0_audit", anchor_rank, 10, anchor_rank, name, "diagnostic",
                          "python -B lexical_matching_eval.py", candidate_hit=stage_hit)
        record.update(baseline_version="v33", **{f"oracle_r{k}": v for k, v in result["raw_retained_oracle"].items()})
        entries.append(record)
        print(name, json.dumps(result[name], ensure_ascii=True), flush=True)
    (AUDIT / "audit.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    update_experiments(entries)


def residual(pool, anchor, known, prior, scores, margin):
    revised = anchor.copy()
    for q, (candidates, chosen) in enumerate(zip(pool, anchor, strict=True)):
        matches = candidates[:, None] == chosen[None, :]
        score = scores[q]
        eligible = np.isfinite(prior[q]) & np.isfinite(score)
        add = np.flatnonzero(eligible & ~matches.any(1))
        drop = np.flatnonzero(eligible & matches[:, 5:].any(1))
        if not len(add) or not len(drop):
            continue
        a, b = np.meshgrid(add, drop)
        same_group = known[candidates[a]] == known[candidates[b]]
        relative_prior = prior[q, a] - prior[q, b]
        scale = np.ptp(score[eligible])
        gain = (score[a] - score[b]) / max(float(scale), 1e-8)
        allowed = same_group & (gain >= margin) & (relative_prior >= -.12)
        if allowed.any():
            index = np.unravel_index(np.where(allowed, gain, -np.inf).argmax(), allowed.shape)
            revised[q, matches[b[index]].argmax()] = candidates[a[index]]
    return revised


def evaluate(out, predictions, command, folds, timings):
    gold, qids, data = benchmark()
    pool = data["retained"]
    logs, per_query, ranks = [], [], {"qids": qids}
    recoveries = {}
    versions = ("v38_", "v39_", "v40_")
    current = next(iter(predictions)).split("_", 1)[0] + "_"
    exclude = versions[versions.index(current):]
    for name in PARTITIONS:
        anchor, known, prior, audit_order = (data[f"{name}_{key}"] for key in
                                            ("anchor", "known", "prior", "audit_order"))
        before = ranks_of(anchor, gold)
        coverage = ranks_of(audit_order, gold)
        previous = []
        with ERRORS.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                if (row.get("partition") == name and row.get("new_hit") == "1"
                        and not row["experiment"].startswith(exclude)):
                    previous.append(row["query_id"])
        for key, score in predictions.items():
            after = residual(pool, anchor, known, prior, score, .12)
            if not np.array_equal(known[after], known[anchor]):
                raise ValueError("Lexical residual changed the incumbent slot allocation")
            rank = ranks_of(after, gold)
            new = (rank <= 10) & (before > 10)
            lost = (rank > 10) & (before <= 10)
            standalone = ranks_of(np.take_along_axis(pool, np.argsort(-score, axis=1, kind="stable"), axis=1), gold)
            standalone_new = (standalone <= 10) & (before > 10)
            allowed = np.isfinite(prior)
            actionable = (((pool == gold[:, None]) & allowed).any(1)) | (before <= 10)
            record = describe(key, rank, 10, before, name, "held fold diagnostic", command, candidate_hit=actionable)
            record.update(baseline_version="v33", swaps=int((after != anchor).any(1).sum()),
                          historical_unique_recoveries=int((new & ~np.isin(qids.astype(str), previous)).sum()),
                          standalone_new_hits=int(standalone_new.sum()), standalone_r10=float((standalone <= 10).mean()),
                          retained_outside_recoveries=int((standalone_new & (data[f"{name}_actual_stage_rank"] > 300)).sum()),
                          oracle_r100=float((coverage <= 100).mean()), oracle_r200=float((coverage <= 200).mean()),
                          oracle_r300=float((coverage <= 300).mean()),
                          folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds], **timings)
            record.update({f"standalone_r{k}": value for k, value in metrics(standalone, 300)["recall"].items()})
            logs.append(record)
            ranks[f"{name}_{key}"] = rank
            ranks[f"{name}_{key}_standalone"] = standalone
            recoveries[name, key] = new
            per_query.extend((key, name, qid, int(o <= 10), int(r <= 10), int(n), int(l),
                              "", "", "", "", int(r) if r <= 10 else "")
                             for qid, o, r, n, l in zip(qids, before, rank, new, lost, strict=True))
            print(name, key, f"{record['r10']:.5f}", "new/lost", record["new_hits"], record["lost_hits"],
                  "standalone new", record["standalone_new_hits"], "folds", record["folds"], flush=True)
    for row in logs:
        key = row["experiment"]
        row["unique_query_recoveries_main_or_alternate"] = int((recoveries["main", key] | recoveries["alternate", key]).sum())
    temp = ERRORS.with_suffix(".tmp")
    with ERRORS.open(newline="", encoding="utf-8") as source, temp.open("w", newline="", encoding="utf-8") as dest:
        writer = csv.writer(dest)
        writer.writerows(row for row in csv.reader(source) if row[0] not in predictions)
        writer.writerows(per_query)
    temp.replace(ERRORS)
    np.savez_compressed(out / "query_ranks.npz", **ranks)
    (out / "metrics.json").write_text(json.dumps(logs, indent=2) + "\n", encoding="utf-8")
    update_experiments(logs)
    return logs


if __name__ == "__main__":
    audit()

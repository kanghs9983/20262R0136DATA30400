"""Prepare anonymous same-group ranking slates and evaluate GPU scores locally."""
import argparse
import csv
import hashlib
import json
from functools import cache
from pathlib import Path

import numpy as np
from lightgbm import Booster
from sklearn.model_selection import GroupKFold

from attribute_residual import recover
from attribute_transfer import OUT as ATTRIBUTES
from cold_ranking import normalized
from indexed_phrase_residual import OUT as INDEXED, REFERENCE, choose_swaps
from lexical_residual import OUT as V31
from ownership_residual import expert_scores
from retrieval_audit import ERRORS, baseline, changes, describe, ranks_of, update_experiments

OUT = Path("outputs/v35_gpu_boundary")
WIDTH = 32
PARTITIONS = ("main", "alternate")


def training_arrays():
    items, gold, qids, cases = baseline()
    with np.load(V31 / "ranker_features.npz") as saved:
        pool, features = saved["pool"], saved["features"]
    folds = np.empty(len(gold), dtype=np.int8)
    for i, (_, held) in enumerate(GroupKFold(4).split(gold, groups=gold)):
        folds[held] = i
    data, ids, valid, roles, target = [], [], [], [], []
    with np.load(INDEXED / "features.npz") as cached:
        if not np.array_equal(cached["qids"], qids):
            raise ValueError("Reference phrase evidence uses another validation split")
        for name in PARTITIONS:
            known, _, _ = cases[name]
            ref, ends, phrase = (cached[f"{name}_{key}"] for key in ("pool","ends","x"))
            reference = np.full((*pool.shape, phrase.shape[-1]), np.nan, np.float32)
            for row, (lo, hi) in enumerate(zip(ends[:-1], ends[1:])):
                if hi == lo:
                    continue
                local = ref[lo:hi]
                at = np.searchsorted(local, pool[row]).clip(max=len(local)-1)
                hit = local[at] == pool[row]
                reference[row, hit] = phrase[lo+at[hit]]
            for group in (False, True):
                allowed = known[pool] == group
                cols = np.argsort(~allowed, axis=1, kind="stable")[:, :WIDTH]
                keep = np.take_along_axis(allowed, cols, axis=1)
                rows = np.arange(len(gold))[:, None]
                row_ids = pool[rows, cols]
                values = np.concatenate((features[rows, cols], reference[rows, cols]), axis=-1)
                values = np.where(keep[..., None], values.clip(-10000, 10000), np.nan)
                data.append(values.astype(np.float16))
                ids.append(row_ids)
                valid.append(keep)
                roles.append(np.full(len(gold), int(group), dtype=np.int8))
                target.append(keep & (row_ids == gold[:, None]))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "slates.npz", features=np.concatenate(data), valid=np.concatenate(valid),
                        target=np.concatenate(target), group=np.concatenate(roles), fold=np.tile(folds, 4))
    np.savez_compressed(OUT / "mapping.npz", qids=qids, items=np.stack(ids), valid=np.stack(valid))
    print("Anonymous slates", len(gold)*4, "candidate pairs", int(np.sum(valid)), flush=True)


def stage(prefix="gpu_boundary"):
    folder = OUT / "transport"
    folder.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    chunks = []
    with (OUT / "slates.npz").open("rb") as stream:
        for index, block in enumerate(iter(lambda: stream.read(4*1024*1024), b"")):
            digest.update(block)
            p = folder / f"{prefix}_{index:02d}.part"
            p.write_bytes(block)
            chunks.append(p)
    runner = folder / f"run_{prefix}.py"
    runner.write_text(
        "import hashlib\nfrom pathlib import Path\nimport runpy\nimport sys\n\n"
        f"root = Path('/content')\nsource = root / '{prefix}_slates.npz'\ndigest = hashlib.sha256()\n"
        f"with source.open('wb') as out:\n    for name in {[p.name for p in chunks]!r}:\n"
        "        part = (root / name).read_bytes()\n        digest.update(part)\n        out.write(part)\n"
        f"if digest.hexdigest() != {digest.hexdigest()!r}:\n    raise ValueError('Slate checksum mismatch')\n"
        "trainer = root / 'gpu_boundary_ranker.py'\n"
        f"sys.argv = [str(trainer), str(source), '/content/{prefix}_scores.npz']\n"
        "_ = runpy.run_path(str(trainer), run_name='__main__')\n", encoding="utf-8")
    print("Transport chunks", len(chunks), flush=True)


@cache
def anchors():
    items, gold, qids, cases = baseline()
    with np.load(V31 / "ranker_features.npz") as data:
        pool, attrs = data["pool"], data["features"][..., -17:]
    booster = Booster(model_file=str(ATTRIBUTES / "model.txt"))
    support = booster.predict(attrs.reshape(-1, 17), raw_score=True).reshape(pool.shape)
    result = {}
    with np.load(INDEXED / "features.npz") as data, np.load(INDEXED / "oof_scores.npz") as scorer, \
            np.load(REFERENCE) as original:
        for name, (known, anchor, prior) in cases.items():
            p, e, base, pair = (data[f"{name}_{key}"] for key in ("pool","ends","base","paired"))
            indexed = choose_swaps(anchor, p, e, base, pair, scorer[name], "concordant")
            v33 = recover(items, pool, attrs, support, indexed, known, prior)
            expected = {"main": 3238, "alternate": 3220}[name]
            if ((v33 == gold[:, None]).any(1)).sum() != expected:
                raise ValueError("Cannot reproduce v33 anchor metrics")
            prior_args = [original[f"{name}_{key}"] for key in ("pool","ends","base","paired")]
            legacy = expert_scores(items, known, prior, *prior_args)
            result[name] = v33, known, legacy
    return items, gold, qids, result


def revise(anchor, ids, valid, rank, original, prior, strict):
    result = anchor.copy()
    for q in range(len(anchor)):
        proposal = None
        for kind in (0, 1):
            c = ids[kind, q]
            active = valid[kind, q]
            current = c[:, None] == anchor[q, None, :]
            new_score = rank[kind, q]
            match = c[:, None] == original[q, None, :]
            has_prior = match.any(1)
            old_score = np.where(has_prior, prior[q, match.argmax(1)], -np.inf)
            allowed = active & np.isfinite(old_score)
            add = np.flatnonzero(allowed & ~current.any(1))
            drop = np.flatnonzero(allowed & current.any(1))
            if not len(add) or not len(drop):
                continue
            a, b = np.meshgrid(add, drop)
            gain = new_score[a]-new_score[b]
            previous = old_score[a]-old_score[b]
            keep = ((gain >= (.25 if strict else .14)) & (previous >= (-.12 if strict else -.03))
                    & (new_score[a] >= -.38) & (old_score[b] <= -.18))
            if keep.any():
                merit = np.where(keep, .65*gain+.35*previous, -np.inf)
                index = np.unravel_index(merit.argmax(), merit.shape)
                if proposal is None or merit[index] > proposal[0]:
                    proposal = merit[index], current[b[index]].argmax(), c[a[index]]
        if proposal:
            result[q, proposal[1]] = proposal[2]
    return result


def evaluate(prefix="gpu_boundary", command="python gpu_boundary.py --evaluate"):
    items, gold, qids, cases = anchors()
    with np.load(OUT / "mapping.npz") as data:
        if not np.array_equal(qids, data["qids"]):
            raise ValueError("GPU validation uses other query IDs")
        ids = data["items"].reshape(2, 2, len(qids), WIDTH)
        valid = data["valid"].reshape(ids.shape)
    with np.load(OUT / "colab_scores.npz") as remote:
        gpu, seconds, peak = str(remote["gpu"]), float(remote["seconds"]), float(remote["gpu_mib"])
        method = {name: remote[name].reshape(ids.shape) for name in ("hard_negative","view_dropout")}
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, comparisons = [], []
    for p, name in enumerate(PARTITIONS):
        anchor, known, prior = cases[name]
        old = ranks_of(anchor, gold)
        for variant, scores in method.items():
            scale = np.stack([normalized(c, np.where(v, s, -1e4), v)
                              for c, s, v in zip(ids[p], scores[p], valid[p])])
            for strict in (False, True):
                revised = revise(anchor, ids[p], valid[p], scale, items, prior, strict)
                if not np.array_equal(known[anchor], known[revised]):
                    raise ValueError("A within-group policy changed the group allocation")
                rank = ranks_of(revised, gold)
                key = f"{prefix}_{variant}_{'guard' if strict else 'agree'}"
                row = describe(key, rank, 10, old, name, "validation", command,
                               candidate_hit=(valid[p] & (ids[p] == gold[None, :, None])).any((0, 2)) | (old <= 10))
                row.update(gpu=gpu, gpu_peak_allocated_mib=peak, train_and_score_seconds=seconds,
                           baseline_version="v33", folds=[changes(rank[h], old[h])["delta_hits"] for _, h in folds],
                           swaps=int((revised != anchor).any(1).sum()))
                logs.append(row)
                comparisons.extend(zip((key,)*len(qids), (name,)*len(qids), qids, old, rank))
                print(name, key, row["r10"], "new/lost", row["new_hits"], row["lost_hits"],
                      "folds", row["folds"], flush=True)
    names = {row["experiment"] for row in logs}
    with ERRORS.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        with ERRORS.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as dest:
            writer = csv.writer(dest)
            writer.writerows(row for row in reader if row[0] not in names)
            writer.writerows((key, split, qid, int(old <= 10), int(new <= 10),
                              int(old > 10 and new <= 10), int(old <= 10 and new > 10), "", "", "", "",
                              int(new) if new <= 10 else "")
                             for key, split, qid, old, new in comparisons)
    ERRORS.with_suffix(".tmp").replace(ERRORS)
    update_experiments(logs)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        evaluate()
    else:
        training_arrays()
        stage()

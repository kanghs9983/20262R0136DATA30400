"""Build overlapping v193 title panels with common comparison products."""

from pathlib import Path
import hashlib

import numpy as np

from slate_coverage import HEADS, SOURCE

OUT = Path("outputs/v200_wide_titles")
PANELS = 12


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def panels(champion, known, pool, left, right):
    valid = (pool >= 0) & (left > 0) & (right > 0)
    if not np.all(valid.any(1)):
        raise ValueError("Missing cross-encoder evidence")
    score = np.sqrt(left * right)
    order = np.argsort(-np.where(valid, score, -np.inf), axis=1, kind="stable")
    groups = np.full((len(pool), PANELS, 10), -1, dtype=np.int32)
    priors = np.zeros((*groups.shape, 2), dtype=np.float32)
    for i, row in enumerate(champion):
        positions = {int(pool[i, j]): j for j in order[i] if valid[i, j]}
        # Compare the lowest-prior tail product in each reference group in every panel.
        keep = []
        for indexed in (False, True):
            tail = [p for p in row[5:] if p in positions and known[p] == indexed]
            if tail:
                keep.append(min(tail, key=lambda p: score[i, positions[p]]))
        if not keep:
            continue
        if len(keep) == 1:
            keep.append(-1)
        groups[i, :, :2] = keep
        current = set(row)
        extras = [p for p in positions if p not in current][:PANELS * 8]
        groups[i, :, 2:].T.flat[:len(extras)] = extras
        indices = np.array([positions.get(p, -1) for p in groups[i].flat]).reshape(PANELS, 10)
        priors[i, :, :, 0] = np.where(indices >= 0, left[i, indices], 0)
        priors[i, :, :, 1] = np.where(indices >= 0, right[i, indices], 0)
    return groups, priors


def prepare():
    OUT.mkdir(exist_ok=True)
    old = Path("outputs/v103_cross_swap/official")
    with (np.load(SOURCE / "plan.npz") as plan, np.load("outputs/v38_lexical_translation/benchmark.npz") as truth,
          np.load("outputs/v197_dual_slate_guard/predictions.npz") as champion,
          np.load(Path("outputs") / HEADS[0] / "predictions.npz") as a,
          np.load(Path("outputs") / HEADS[1] / "predictions.npz") as b,
          np.load(old / "official_transport_map.npz") as transport):
        qids = plan["qids"]
        assert all(np.array_equal(z["qids"], qids) for z in (a, b, truth, champion))
        assert transport["input_sha256"].item() == digest(old / "official_tokens.npz")
        local = dict(qids=qids, gold=plan["gold"])
        batches = []
        for view in ("main", "alternate"):
            anchor = champion[view + "_v197_title_veto"]
            known = truth[view + "_known"].astype(bool)
            pool = a[view + "_pool"]
            assert np.array_equal(pool, b[view + "_pool"])
            groups, priors = panels(anchor, known, pool, a[view + "_probability"], b[view + "_probability"])
            local[view + "_items"] = groups
            local[view + "_prior"] = priors
            local[view + "_anchor"] = anchor
            local[view + "_known"] = known
            batches.append(groups)
        raw = np.stack(batches).reshape(-1, 10)
        permutation = np.argsort(np.random.default_rng(304103).permutation(50000))
        indices = np.tile(np.repeat(np.arange(len(qids)), PANELS), 2)
        packed = np.where(raw >= 0, permutation[raw], -1)
        with np.load(SOURCE / "request.npz") as request:
            indices += len(request["fit"])
        unique, restore = np.unique(np.column_stack((indices, packed)), axis=0, return_inverse=True)
        np.savez_compressed(OUT / "plan.npz", **local, restore=restore.reshape(2, len(qids), PANELS))
        np.savez_compressed(OUT / "wide.npz", query=unique[:, 0].astype(np.int32),
                            items=unique[:, 1:].astype(np.int32), source_sha=digest(SOURCE / "request.npz"),
                            docs_sha=digest(Path("outputs/v194_complementary_edits/official/official.npz")))
        print("Title panels", len(unique), "candidates", (unique[:, 1:] >= 0).sum())


if __name__ == "__main__":
    prepare()

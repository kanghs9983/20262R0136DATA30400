"""Stage or collect v102 verification of unseen products recovered by v110 and the lexical ranker."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from evaluate_late_retrieval import V110, decode
from prepare_long_cross import OUT as V102, save_npz


OUT = Path("outputs/v112_expanded_late_cross")
WIDE = Path("outputs/v113_wider_late_cross")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def allocate(existing, sources):
    requested = np.full((len(existing), sum(count for _, count in sources)), -1, np.int32)
    for q, known in enumerate(existing):
        offset = 0
        for source, count in sources:
            row = source[q]
            choice = row[(row >= 0) & ~np.isin(row, known)][:count]
            requested[q, offset:offset+len(choice)] = choice
            known = np.r_[known, choice]
            offset += count
    return requested


def proposal_sources(neural, ranked, coarse, wider=False):
    if wider:
        return (neural[:, :160], 20), (ranked, 35), (coarse[:, :72], 5)
    return (neural, 20), (ranked, 20)


def stage(out):
    wider = out == WIDE
    out.mkdir(parents=True, exist_ok=True)
    qids, products, held_inverse, fingerprint = decode()
    with (
        np.load(V110 / "predictions.npz", allow_pickle=False) as retrieval,
        np.load("outputs/v31_lexical_residual/ranker_oof.npz", allow_pickle=False) as previous,
        np.load(V102 / "mapping.npz", allow_pickle=False) as old,
    ):
        if not all(np.array_equal(z["qids"], qids) for z in (retrieval, previous, old)):
            raise ValueError("The new retrieval and lexical banks use different queries")
        ranked = np.take_along_axis(previous["pool"], np.argsort(-previous["lambdarank"], axis=1,
                                                                kind="stable"), axis=1)
        old_items = old["held_items"]
        sources = proposal_sources(retrieval["late"], ranked, retrieval["coarse"], wider)
    if wider:
        with np.load(OUT / "verified_scores.npz", allow_pickle=False) as scored:
            if not np.array_equal(qids, scored["qids"]):
                raise ValueError("The previous verification uses different queries")
            old_items = np.column_stack((old_items, scored["items"]))
    requested = allocate(old_items, sources)
    order = np.argsort(held_inverse)
    ordinal = np.argsort(products).astype(np.int32)
    items = np.where(requested[order] >= 0, ordinal[requested[order]], -1)
    request = out / "requested_items.npz"
    save_npz(request, items=items, input_sha256=fingerprint)
    save_npz(out / "local_mapping.npz", qids=qids, items=requested, order=held_inverse,
             request_sha256=digest(request))
    print("Prepared", int((items >= 0).sum()), "new validation-only candidate pairs", flush=True)


def collect(path, out):
    with np.load(path, allow_pickle=False) as remote, np.load(out / "local_mapping.npz", allow_pickle=False) as local:
        if remote["request_sha256"].item() != local["request_sha256"].item():
            raise ValueError("New text scores came from a different request")
        raw = remote["scores"][local["order"]]
        if raw.shape != local["items"].shape or not np.array_equal(np.isfinite(raw), local["items"] >= 0):
            raise ValueError("The supplementary verification scores are incomplete")
        qids, items, gpu, seconds = local["qids"], local["items"], remote["gpu"].item(), remote["seconds"].item()
        measurement = {key: remote[key] for key in ("gpu_peak_allocated_mib",) if key in remote}
    if out == WIDE:
        with np.load(OUT / "verified_scores.npz", allow_pickle=False) as scored:
            if not np.array_equal(qids, scored["qids"]):
                raise ValueError("The previous verification uses different queries")
            items = np.column_stack((scored["items"], items))
            raw = np.column_stack((scored["scores"], raw))
            seconds += scored["seconds"].item()
            if scored["gpu"].item() != gpu:
                gpu = f"{scored['gpu'].item()} and {gpu}"
        if any(len(row[row >= 0]) != len(set(row[row >= 0])) for row in items):
            raise ValueError("The verification contains duplicate products")
    save_npz(out / "verified_scores.npz", qids=qids, items=items, scores=raw, gpu=gpu, seconds=seconds,
             experiment="v113" if out == WIDE else "v112", **measurement)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument("--wider", action="store_true")
    args = parser.parse_args()
    out = WIDE if args.wider else OUT
    collect(args.collect, out) if args.collect else stage(out)

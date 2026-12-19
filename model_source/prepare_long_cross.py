"""Prepare a de-identified Colab archive and evaluate downloaded v102 scores locally."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoTokenizer

from address_candidate_verifier import OUT as V98, deduplicate
from address_posterior_portfolio import OUT as V95
from evidence_cross_encoder import CHECKPOINT, packed_tokens
from expanded_candidate_union import append_errors
from independent_evidence_consensus import OUT as V89
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import validation
from main import top, words
from retrieval_audit import changes, describe, ranks_of, update_experiments


OUT = Path("outputs/v102_long_cross")
REMOTE = OUT / "colab_payload.tar"
COMMAND = "cache/context-env/Scripts/python.exe -B prepare_long_cross.py"
SEED = 304102


def clean_inputs(catalog, all_rows, held, *, full_fields=False):
    ids = [str(row["item_id"]) for row in catalog]
    queries = {str(row["query_id"]).casefold() for row in (*all_rows, *held)}
    blocked = set(value.casefold() for value in ids) | queries
    token = re.compile(r"(?<!\w)[a-z]+[0-9]+(?!\w)", re.I)

    def clean(value):
        return token.sub(lambda m: " " if m[0].casefold() in blocked else m[0], words(value))

    titles = [clean(row["title"]) for row in catalog]
    feature_limit, description_limit = (None, None) if full_fields else (550, 450)
    docs = [" ".join((title, clean(row["store"]), clean(row["features"])[:feature_limit],
                      clean(row["description"])[:description_limit])) for title, row in zip(titles, catalog, strict=True)]
    return titles, docs, [[clean(review) for review in row["reviews"]] for row in (*all_rows, *held)]


def mine(titles, docs, reviews, fit_count, targets, allowed):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, dtype=np.float32,
                                 token_pattern=r"(?u)\b\w+(?:[-./]\w+)*\b")
    corpus = vectorizer.fit_transform(docs)
    title = vectorizer.transform(titles)
    query = vectorizer.transform(" ".join(views) for views in reviews)
    query_bank = np.empty((fit_count, 32), np.int32)
    family_bank = np.empty_like(query_bank)
    dev_items = np.empty((len(reviews) - fit_count, 64), np.int32)
    searchable, family = corpus[allowed].T.tocsc(), title[allowed].T.tocsc()
    for first in range(0, fit_count, 96):
        part = slice(first, min(first + 96, fit_count))
        gold = targets[part]
        for dest, scores in ((query_bank, query[part] @ searchable), (family_bank, title[gold] @ family)):
            scores = scores.toarray()
            scores[np.arange(len(gold)), np.searchsorted(allowed, gold)] = -np.inf
            dest[part] = allowed[top(scores, dest.shape[1])]
    for first in range(fit_count, len(reviews), 96):
        section = slice(first, first + 96)
        dev_items[first-fit_count:first-fit_count+96] = top((query[section] @ corpus.T).toarray(), 64)
    return query_bank, family_bank, dev_items


def save_npz(path, **arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def package(token_archive):
    temporary = REMOTE.with_suffix(".tmp")
    with tarfile.open(temporary, "w") as archive:
        archive.add(token_archive, arcname="training_tokens.npz")
        archive.add(Path("long_cross_encoder.py"), arcname="long_cross_encoder.py")
        for name in ("config.json", "model.safetensors"):
            archive.add(CHECKPOINT / name, arcname=f"model/{name}")
    temporary.replace(REMOTE)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    token_archive = OUT / "training_tokens.npz"
    if token_archive.exists() and (OUT / "mapping.npz").exists():
        package(token_archive)
        print("Reusing v102 tokens", REMOTE.stat().st_size, "archive bytes", flush=True)
        return
    catalog, catalog_ids, fit_rows, held, ids = validation()
    gold, qids, _ = benchmark()
    if not np.array_equal(ids, qids):
        raise ValueError("Held query split differs from v95")
    prod = {value: i for i, value in enumerate(catalog_ids)}
    fit_gold = np.array([prod[row["item_id"]] for row in fit_rows])
    if np.intersect1d(fit_gold, gold).size:
        raise ValueError("Training products intersect the fixed validation set")
    rng = np.random.default_rng(SEED)
    train, dev = next(GroupShuffleSplit(1, test_size=.05, random_state=SEED).split(fit_rows, groups=fit_gold))
    train, dev = rng.permutation(train), rng.permutation(dev)
    order = rng.permutation(len(held))
    titles, docs, reviews = clean_inputs(catalog, [fit_rows[i] for i in np.r_[train, dev]], [held[i] for i in order])
    fit_targets, dev_targets = fit_gold[train], fit_gold[dev]
    kept_products = np.unique(fit_targets)
    start = time.perf_counter()
    query_bank, family_bank, dev_items = mine(
        titles, docs, reviews[:len(fit_rows)], len(train), fit_targets, kept_products
    )
    print("v102 mined", len(train), "train groups", len(dev), "dev groups",
          "dev R@64", round(float((dev_items == dev_targets[:, None]).any(1).mean()), 5), flush=True)
    comparisons = {}
    with np.load(V95 / "predictions.npz") as wide, np.load(V98 / "predictions.npz") as address, \
         np.load(V89 / "predictions.npz") as parent, np.load(V68 / "predictions.npz") as champion:
        if not all(np.array_equal(a["qids"], qids) for a in (wide, address, parent, champion)):
            raise ValueError("Candidate caches use another validation order")
        for view in PARTITIONS:
            comparisons[f"{view}_v95"] = wide[f"{view}_v95_two_rankers"][:, :36]
            comparisons[f"{view}_v89"] = parent[f"{view}_v89_agreement"][:, :10]
            comparisons[f"{view}_v68"] = champion[f"{view}_v68_reference_only_pool"][:, :10]
            comparisons[f"{view}_address"] = address[f"{view}_items"]
    held_items = deduplicate(comparisons.values())
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    title = packed_tokens(tokenizer, titles, 40).astype(np.uint16)
    doc = packed_tokens(tokenizer, docs, 82).astype(np.uint16)
    tokens = packed_tokens(tokenizer, [review for views in reviews for review in views], 208)
    tokens = tokens.reshape(len(reviews), 5, 208).astype(np.uint16)
    common = np.bincount(np.concatenate([np.unique(row) for row in title]).astype(np.int32),
                         minlength=len(tokenizer))
    idf = np.log1p(len(catalog)/(1+common)).astype(np.float32)
    idf[(common == 0) | (common > len(catalog)*.15)] = 0
    idf[tokenizer.all_special_ids] = 0
    doc_order = rng.permutation(len(catalog))
    permutation = np.argsort(doc_order).astype(np.int32)
    remote_held = np.where(held_items[order] >= 0, permutation[held_items[order]], -1)
    save_npz(token_archive, title=title[doc_order], document=doc[doc_order], idf=idf,
             special=np.array([tokenizer.pad_token_id, tokenizer.cls_token_id, tokenizer.sep_token_id]),
             train_reviews=tokens[:len(train)], dev_reviews=tokens[len(train):len(fit_rows)],
             held_reviews=tokens[len(fit_rows):], target=permutation[fit_targets],
             fit_catalog=permutation[kept_products], hard_query=permutation[query_bank],
             hard_family=permutation[family_bank], dev_items=permutation[dev_items],
             dev_target=permutation[dev_targets], held_items=remote_held)
    with token_archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    save_npz(OUT / "mapping.npz", qids=qids, gold=gold, held_order=order, held_items=held_items,
             input_sha256=digest, **comparisons)
    package(token_archive)
    result = {"status": "prepared", "fit_queries": len(train), "development_queries": len(dev),
              "held_queries": len(held), "held_pairs": int((held_items >= 0).sum()),
              "held_slate_oracle": float((held_items == gold[:, None]).any(1).mean()),
              "archive_bytes": REMOTE.stat().st_size, "mining_and_prep_seconds": time.perf_counter()-start,
              "input_sha256": digest}
    (OUT / "prepared.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


def rerank(items, raw, base, prior):
    standalone = np.take_along_axis(items, np.argsort(-raw, axis=1, kind="stable"), axis=1)
    fusion, boundary = np.empty_like(items), base.copy()
    for q, (pool, score, incumbent, old_order) in enumerate(zip(items, raw, base, prior, strict=True)):
        lookup = {item: i for i, item in enumerate(pool) if item >= 0}
        rank = np.argsort(np.argsort(-score, kind="stable"), kind="stable") + 1
        votes = np.where(pool >= 0, .45/(12+rank), -np.inf)
        old_order = np.r_[incumbent, old_order[(old_order >= 0) & ~np.isin(old_order, incumbent)]]
        for j, item in enumerate(old_order, 1):
            votes[lookup[item]] += .55/(12+j)
        fusion[q] = pool[np.argsort(-votes, kind="stable")]
        incumbent_scores = score[[lookup[x] for x in incumbent]]
        candidates = ~np.isin(pool, incumbent)
        strongest = np.argmax(np.where(candidates, score, -np.inf))
        omit = 5 + np.argmin(incumbent_scores[5:])
        if score[strongest] > np.sort(incumbent_scores)[-3]:
            boundary[q, omit] = pool[strongest]
    return {"standalone": standalone, "posterior": fusion, "boundary": boundary}


def evaluate(path, continuation=False):
    version = "v104" if continuation else "v102"
    destination = path.parent if continuation else OUT
    reproduce = f"{COMMAND} --evaluate {path}" + (" --continuation" if continuation else "")
    with np.load(path, allow_pickle=False) as remote, np.load(OUT / "mapping.npz", allow_pickle=False) as data:
        if remote["input_sha256"].item() != data["input_sha256"].item():
            raise ValueError("Colab scores use a different input archive")
        gold, qids, items = (data[key] for key in ("gold", "qids", "held_items"))
        raw = remote["scores"][np.argsort(data["held_order"])]
        if raw.shape != items.shape or not np.array_equal(np.isfinite(raw), items >= 0):
            raise ValueError("Returned score layout differs from the frozen slate")
        _, aligned_ids, cases = benchmark()
        if not np.array_equal(qids, aligned_ids):
            raise ValueError("Benchmark groups use another query order")
        git_commit = subprocess.check_output(
            ["git", "log", "-1", "--format=%H", "--", "long_cross_encoder.py"],
            text=True,
        ).strip()
        records, errors, outputs = [], [], {"qids": qids}
        for view in PARTITIONS:
            previous = data[f"{view}_v95"]
            base = data[f"{view}_v89"]
            before = ranks_of(base, gold)
            champ = ranks_of(data[f"{view}_v68"], gold)
            old = ranks_of(previous[:, :10], gold)
            oracle = (items == gold[:, None]).any(1)
            indexed = cases[f"{view}_known"][gold].astype(bool)
            for method, result in rerank(items, raw, base, previous).items():
                key = f"{version}_cross_{method}"
                final = ranks_of(result, gold)
                row = describe(key, final, result.shape[1], before, view, "validation", reproduce,
                               candidate_hit=oracle)
                hits = final <= 10
                recovery = hits & (before > 10) & (champ > 10) & (old > 10)
                row.update(baseline_version="v89", delta_hits_vs_v68=changes(final, champ)["delta_hits"],
                           delta_hits_vs_v95=changes(final, old)["delta_hits"], git_commit=git_commit,
                           unique_recovery=int(recovery.sum()),
                           indexed_new=int((hits & (before > 10) & indexed).sum()),
                           unindexed_new=int((hits & (before > 10) & ~indexed).sum()),
                           selected_epoch=int(remote["epoch"]), gpu=remote["gpu"].item(),
                           train_seconds=float(remote["train_seconds"]), inference_seconds=float(remote["inference_seconds"]),
                           gpu_peak_allocated_mib=float(remote["gpu_mib"]), oracle=float(oracle.mean()))
                records.append(row)
                outputs[f"{view}_{key}"] = result
                errors.append((key, view, qids, before, final))
                print(view, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"])
        history = json.loads(remote["history"].item())
        best_epoch = next(row for row in history if row["epoch"] == int(remote["epoch"]))
        training_method = ("Cross-encoder continuation with model-mined negatives" if continuation
                           else "Token cross encoder with seven negatives")
        development = {"experiment": f"{version}_cross_training", "partition": "development",
                       "method": training_method, "status": "complete",
                       **best_epoch, "gpu": remote["gpu"].item(), "git_commit": git_commit,
                       "train_seconds": float(remote["train_seconds"]),
                       "reproduce": ("colab --auth oauth2 exec --session data304-v102 --file launch_cross_continuation.py"
                                     if continuation else
                                     "cache/context-env/Scripts/python.exe -B long_cross_colab.py launch")}
        append_errors(errors)
        update_experiments([development, *records])
        save_npz(destination / "predictions.npz", **outputs)
        (destination / "development.json").write_text(json.dumps(history, indent=2)+"\n", encoding="utf-8")
        (destination / "metrics.json").write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", type=Path)
    parser.add_argument("--continuation", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.evaluate, args.continuation)
    else:
        if args.continuation:
            parser.error("--continuation requires --evaluate")
        prepare()


if __name__ == "__main__":
    main()

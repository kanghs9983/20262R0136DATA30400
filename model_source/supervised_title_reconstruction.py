"""Predict sparse title descriptors from review text using product-disjoint supervision."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F

from boundary_posterior import OUT as V72
from check_submission import check
from competitive_query_ensemble import scatter
from expanded_candidate_union import append_errors
from independent_reference_cascade import OUT as V82, SUBMISSION as BASE
from independent_review_votes import invariants
from indexed_phrase_slot_ensemble import verify_submission_hashes
from indexed_source_attribution import OUT as V68, SUBMISSION as CHAMPION
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import DATA, TOKEN, validation
from lexical_translation import binary, inputs, padded_terms
from main import queries, records, submit, top
from portable_recovery_cascade import production_posterior
from product_language import prune_rows
from retrieval_audit import changes, describe, ranks_of, update_experiments
from review_omission_veto import verify
from v04_rival_fusion import read_anchors

OUT = Path("outputs/v88_supervised_title_reconstruction")
SUBMISSION = Path("submission/v88_supervised_title_reconstruction/2024320335_final.csv")
COMMAND = "cache/context-env/Scripts/python.exe -B supervised_title_reconstruction.py"
POLICIES = ("title_consensus", "title_residual")


class DescriptorModel(nn.Module):
    def __init__(self, review_size, title_size):
        super().__init__()
        self.embedding = nn.Embedding(review_size+1, 160, padding_idx=0)
        self.encoder = nn.Sequential(nn.LayerNorm(160), nn.Linear(160, 224), nn.GELU(), nn.Dropout(.15))
        self.head = nn.Linear(224, title_size)

    def forward(self, inputs):
        embedded = self.embedding(inputs)
        pooled = embedded.sum(1)/inputs.ne(0).sum(1, keepdim=True).clamp(min=1)
        return self.head(self.encoder(pooled)).float()


def fit_model(review, title, paired, nfit, device):
    model = DescriptorModel(review.shape[1], title.shape[1]).to(device)
    targets = padded_terms(title[paired[:nfit]], 24)
    descriptors = torch.as_tensor(targets.clip(min=0), dtype=torch.long, device=device)
    exists = torch.as_tensor(targets >= 0, device=device)
    packed = torch.as_tensor(padded_terms(review[:nfit], 42)+1, dtype=torch.long, device=device)
    occurrences = np.bincount(title[paired[:nfit]].indices, minlength=title.shape[1])
    background = ((occurrences+.5)/(occurrences.sum()+.5*len(occurrences))).astype(np.float32)
    freq = torch.as_tensor(background, device=device)
    with torch.no_grad():
        model.head.bias.copy_(freq.log())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.025)
    scaler = torch.amp.GradScaler("cuda")
    rng = np.random.default_rng(8801)
    start = time.perf_counter()
    for epoch in range(5):
        model.train()
        order = rng.permutation(nfit)
        mass = 0.
        for first in range(0, nfit, 144):
            section = order[first:first+144]
            tokens = packed[section]
            tokens = tokens.masked_fill(torch.rand(tokens.shape, device=device) < .16, 0)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(tokens)
            target = descriptors[section]
            present = exists[section]
            importance = (-freq[target].log()).sqrt()
            importance = importance*present
            logp = F.log_softmax(logits, dim=1).gather(1, target)
            loss = -(logp*importance).sum(1).div(importance.sum(1).clamp(min=1)).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            mass += float(loss.detach())*len(section)
        print("v88 epoch", epoch+1, "descriptor loss", round(mass/nfit, 4), flush=True)
    seconds = time.perf_counter()-start
    torch.save(dict(weights=model.state_dict(), products=torch.as_tensor(paired[:nfit]), background=torch.as_tensor(background),
                    review_size=review.shape[1], title_size=title.shape[1], fit_seconds=seconds), OUT / "model.pt")
    return model, background, seconds


def get_model(review, title, paired, nfit, device):
    path = OUT / "model.pt"
    if not path.exists():
        return fit_model(review, title, paired, nfit, device)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if (not np.array_equal(ckpt["products"].numpy(), paired[:nfit]) or ckpt["review_size"] != review.shape[1]
            or ckpt["title_size"] != title.shape[1]):
        raise ValueError("A reconstructed title model uses a different training product split")
    model = DescriptorModel(review.shape[1], title.shape[1]).to(device)
    model.load_state_dict(ckpt["weights"])
    return model, ckpt["background"].numpy(), float(ckpt["fit_seconds"])


@torch.inference_mode()
def score(model, background, review, title, candidates, device, catalog_search):
    model.eval()
    packed = padded_terms(review, 42)+1
    weights = normalize(title, norm="l1").tocsr()
    sparse_title = padded_terms(title, 24) if not catalog_search else None
    prior = torch.as_tensor(background, device=device)
    out = np.zeros(candidates.shape, np.float32)
    ranking = np.empty((len(review.indptr)-1, 300), np.int32) if catalog_search else None
    for lo in range(0, len(packed), 96):
        hi = min(lo+96, len(packed))
        tokens = torch.as_tensor(packed[lo:hi], device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(tokens)
        signal = (logits.log_softmax(1)-prior.log()).clamp(0, 12).cpu().numpy()
        if catalog_search:
            value = np.asarray(weights @ signal.T).T
            ranking[lo:hi] = top(value, 300)
            out[lo:hi] = np.take_along_axis(value, candidates[lo:hi].clip(min=0), axis=1)
        else:
            selected = sparse_title[candidates[lo:hi].clip(min=0)]
            supported = selected >= 0
            values = signal[np.arange(hi-lo)[:, None, None], selected.clip(min=0)]
            out[lo:hi] = (values*supported).sum(2)/supported.sum(2).clip(min=1)
    out[candidates < 0] = -np.inf
    return out, ranking


def revise(base, parent, pool, prior, signal, method):
    result = base.copy()
    for q, row in enumerate(pool):
        match = row[:, None] == base[q]
        a = np.flatnonzero((row >= 0) & ~match.any(1) & (prior[q] >= .007))
        b = np.flatnonzero((match[:, 5:] & (base[q, 5:] == parent[q, 5:])).any(1) & (prior[q] <= .050))
        if not len(a) or not len(b):
            continue
        a, b = np.meshgrid(a, b)
        evidence = signal[q, a]-signal[q, b]
        previous = prior[q, a]-prior[q, b]
        useful = (signal[q, a] >= .55) & (prior[q, a] >= .75*prior[q, b])
        if method == "title_consensus":
            useful &= (evidence >= .44) & (previous >= .002)
        else:
            useful &= (evidence >= .75) & (previous >= -.003)
        if useful.any():
            best = np.unravel_index(np.where(useful, evidence+9*previous, -np.inf).argmax(), useful.shape)
            result[q, match[b[best]].argmax()] = row[a[best]]
    return result


def evaluate(review, title, model, background, qids, gold, nfit, train_seconds, device):
    t = time.perf_counter()
    _, _, data = benchmark()
    folds = list(GroupKFold(4).split(gold, groups=gold))
    logs, differences, saved = [], [], {"qids": qids}
    with np.load(V68 / "predictions.npz") as v68, np.load(V82 / "predictions.npz") as v82, np.load(V72 / "predictions.npz") as v72:
        if not all(np.array_equal(z["qids"], qids) for z in (v68, v82, v72)):
            raise ValueError("Title reconstruction uses a different held split")
        for name in PARTITIONS:
            base, parent = v82[f"{name}_v82_combined"], v68[f"{name}_v68_reference_only_pool"]
            pool, prior = v72[f"{name}_pool"], v72[f"{name}_scores"]
            clock = time.perf_counter()
            values, ranking = score(model, background, review[nfit:], title, pool, device, name == "main")
            inference = time.perf_counter()-clock
            if ranking is not None:
                saved["catalog_ranking"] = ranking
                rank = ranks_of(ranking, gold)
                recovered = (rank <= 300) & (ranks_of(data["retained"], gold) > 300)
                catalog = dict(standalone_r10=float((rank <= 10).mean()), standalone_r100=float((rank <= 100).mean()),
                               standalone_r300=float((rank <= 300).mean()), outside_retained_300=int(recovered.sum()))
                (OUT / "catalog.json").write_text(json.dumps(catalog, indent=2)+"\n", encoding="utf-8")
                print(catalog, flush=True)
            before, older = ranks_of(base, gold), ranks_of(parent, gold)
            coverage = (before <= 10) | (pool == gold[:, None]).any(1)
            saved[f"{name}_signal"] = values
            for method in POLICIES:
                after = revise(base, parent, pool, prior, values, method)
                invariants(base, parent, after)
                rank = ranks_of(after, gold)
                key = "v88_"+method
                row = describe(key, rank, 10, before, name, "validation", COMMAND, candidate_hit=coverage)
                row.update(baseline_version="v82", candidate_union_oracle=float(coverage.mean()),
                           train_seconds=train_seconds, inference_seconds=inference, swaps=int((base != after).sum()),
                           delta_hits_vs_v68=changes(rank, older)["delta_hits"],
                           folds=[changes(rank[h], before[h])["delta_hits"] for _, h in folds])
                logs.append(row)
                differences.append((key, name, qids, before, rank))
                saved[f"{name}_{key}"] = after
                print(name, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"], "swaps", row["swaps"], flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "predictions.npz", **saved)
    append_errors(differences)
    update_experiments(logs)
    print("v88 scoring wall seconds", round(time.perf_counter()-t), flush=True)


def official_review_features(qids, fit_review):
    from scipy.sparse import load_npz, save_npz

    path = OUT / "test_review.npz"
    order_path = OUT / "test_review_order.npy"
    if path.exists() and order_path.exists():
        if not np.array_equal(np.load(order_path, allow_pickle=False), qids):
            raise ValueError("Cached descriptor inputs use a different official split")
        return load_npz(path)
    _, _, fit, held, _ = validation()
    test = records(DATA / "test_queries.json")
    if not np.array_equal(qids, [r["query_id"] for r in test]):
        raise ValueError("Official title reconstruction inputs changed order")
    v = CountVectorizer(ngram_range=(1, 2), token_pattern=TOKEN, strip_accents="unicode", dtype=np.float32,
                        min_df=4, max_df=.32, max_features=20000)
    learned = v.fit_transform(queries(fit))
    weight = np.log1p(len(fit)/(1+np.bincount(learned.indices, minlength=learned.shape[1]))).astype(np.float32)
    probe = binary(prune_rows(v.transform(queries(held[:64])).multiply(weight).tocsr(), 42))
    if (probe != fit_review[len(fit):len(fit)+probe.shape[0]]).nnz:
        raise ValueError("The reconstructed review vocabulary differs from the validated cache")
    result = binary(prune_rows(v.transform(queries(test)).multiply(weight).tocsr(), 42))
    result.sort_indices()
    save_npz(path, result)
    np.save(order_path, qids, allow_pickle=False)
    return result


def export(method, model, background, review, title, device):
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    chosen = [r for r in metrics if r["experiment"] == "v88_"+method]
    if len(chosen) != 2 or not all(r["delta_hits"] > 0 for r in chosen):
        raise ValueError("The descriptor policy must improve both paired held views")
    verify_submission_hashes(CHAMPION)
    verify(BASE, V82)
    ids, qids, parent, pool, prior = production_posterior()
    base = read_anchors(BASE, qids, ids)
    start = time.perf_counter()
    test = official_review_features(qids, review)
    values, _ = score(model, background, test, title, pool, device, False)
    final = revise(base, parent, pool, prior, values, method)
    invariants(base, parent, final)
    SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
    submit(None, SUBMISSION, qids, ids[final])
    check(SUBMISSION, DATA)
    with SUBMISSION.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    report = dict(submission=SUBMISSION.as_posix(), rows=len(qids), sha256=digest, policy=method,
                  changes_vs_v82=int((final != base).any(1).sum()), changed_queries_vs_v68=int((final != parent).any(1).sum()),
                  seconds=time.perf_counter()-start, kaggle_public_recall_at_10=None)
    (OUT / "submission_check.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", choices=POLICIES)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(8801)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("Use the existing local CUDA environment")
    gpu = torch.device("cuda")
    gold, qids, _ = benchmark()
    paired, nfit, review, _, title, _ = inputs(qids)
    if np.intersect1d(paired[:nfit], gold).size or not np.array_equal(paired[nfit:], gold):
        raise ValueError("Descriptor training overlaps validation products")
    model, background, elapsed = get_model(review, title, paired, nfit, gpu)
    if args.export:
        export(args.export, model, background, review, title, gpu)
    else:
        evaluate(review, title, model, background, qids, gold, nfit, elapsed, gpu)

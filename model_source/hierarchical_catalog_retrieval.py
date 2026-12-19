"""Learn semantic product addresses from catalog vectors and decode them from reviews."""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from expanded_candidate_union import append_errors
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_translation import inputs, padded_terms
from main import top
from retrieval_audit import describe, ranks_of, update_experiments

OUT = Path("outputs/v90_hierarchical_catalog_retrieval")
COMMAND = "cache/context-env/Scripts/python.exe -B hierarchical_catalog_retrieval.py"
CATALOG = Path("outputs/v37_semantic_contrast/local_vectors.npz")
COARSE = 64
TARGET_LEAF_SIZE = 46
METHODS = ("address", "address_and_residual")


def address_book(qids):
    out = OUT / "catalog_addresses.npz"
    if out.exists():
        with np.load(out) as z:
            if not np.array_equal(z["qids"], qids):
                raise ValueError("The address book uses a different catalog representation")
            return z["coarse"], z["leaf"], z["parents"], z["residual"]
    start = time.perf_counter()
    with np.load(CATALOG) as z:
        if not np.array_equal(z["qids"], qids):
            raise ValueError("Semantic catalog vectors use a different product split")
        matrix = normalize(.62*z["titles"]+.38*z["documents"]).astype(np.float32)
    leaves = np.empty(len(matrix), np.int32)
    residual = np.empty_like(matrix)
    parents = []
    with threadpool_limits(limits=6):
        coarse = MiniBatchKMeans(n_clusters=COARSE, batch_size=2048, n_init=3, max_iter=90,
                                 random_state=9001).fit_predict(matrix)
        for group in range(COARSE):
            members = np.flatnonzero(coarse == group)
            n = max(1, round(len(members)/TARGET_LEAF_SIZE))
            submodel = MiniBatchKMeans(n_clusters=n, batch_size=512, n_init=2, max_iter=70, random_state=9001+group)
            assignment = submodel.fit_predict(matrix[members])
            leaves[members] = assignment+len(parents)
            residual[members] = matrix[members]-submodel.cluster_centers_[assignment]
            parents.extend([group]*n)
    residual = normalize(residual).astype(np.float32)
    parents = np.asarray(parents, dtype=np.int32)
    if not np.array_equal(parents[leaves], coarse):
        raise ValueError("A catalog product has inconsistent semantic addresses")
    np.savez_compressed(out, qids=qids, coarse=coarse, leaf=leaves, parents=parents, residual=residual)
    print("Catalog address book", len(matrix), "products", len(parents), "leaves", round(time.perf_counter()-start), "s", flush=True)
    return coarse, leaves, parents, residual


class AddressDecoder(nn.Module):
    def __init__(self, vocab, parents, dimension):
        super().__init__()
        self.dictionary = nn.Embedding(vocab+1, 192, padding_idx=0)
        self.encoder = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 320), nn.GELU(), nn.Dropout(.17),
                                     nn.Linear(320, 240), nn.LayerNorm(240), nn.GELU())
        self.prefix = nn.Linear(240, COARSE)
        self.terminal = nn.Linear(240, len(parents))
        self.local = nn.Linear(240, dimension)

    def forward(self, tokens):
        embed = self.dictionary(tokens)
        x = self.encoder(embed.sum(1)/tokens.ne(0).sum(1, keepdim=True).clamp(min=1))
        return self.prefix(x).float(), self.terminal(x).float(), F.normalize(self.local(x).float(), dim=1)


def fit_decoder(review, paired, nfit, addresses, device, *, synthetic=None, checkpoint=None):
    coarse, leaf, parent, residual = addresses
    model = AddressDecoder(review.shape[1], parent, residual.shape[1]).to(device)
    target = paired[:nfit]
    fit_seconds = 0.
    path = OUT / "decoder.pt" if checkpoint is None else checkpoint
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if not np.array_equal(saved["fit"].numpy(), target) or not np.array_equal(saved["leaves"].numpy(), leaf):
            raise ValueError("The decoder was trained on different catalog addresses or fit products")
        model.load_state_dict(saved["state"])
        return model, float(saved["fit_seconds"])
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(9001)
    token = torch.as_tensor(padded_terms(review[:nfit], 42)+1, device=device)
    allowed = torch.as_tensor(parent[None, :] == np.arange(COARSE)[:, None], device=device)
    vectors = torch.as_tensor(residual, device=device)
    negative_pool = np.ones(len(leaf), dtype=bool)
    if synthetic is not None:
        negative_pool[paired[nfit:]] = False
    by_leaf = [np.flatnonzero((leaf == i) & negative_pool) for i in range(len(parent))]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.022)
    scaler = torch.amp.GradScaler("cuda")
    phases = [("reviews", token, target, 8)]
    if synthetic is not None:
        extra_reviews, extra_products = synthetic
        extra_tokens = torch.as_tensor(padded_terms(extra_reviews, 42)+1, device=device)
        phases = [("catalog", extra_tokens, extra_products, 2), ("reviews", token, target, 6)]
    for phase, words, products, epochs in phases:
        if phase == "reviews" and synthetic is not None:
            for settings in optimizer.param_groups:
                settings["lr"] = .0015
        fit_phase(model, words, products, phase, epochs, optimizer, scaler, rng, coarse, leaf, allowed, vectors, by_leaf, device)
    fit_seconds = time.perf_counter()-start
    torch.save(dict(state=model.state_dict(), fit=torch.as_tensor(target), leaves=torch.as_tensor(leaf),
                    fit_seconds=fit_seconds, peak_mib=torch.cuda.max_memory_allocated()/2**20), path)
    return model, fit_seconds


def fit_phase(model, token, target, phase, epochs, optimizer, scaler, rng, coarse, leaf, allowed, vectors, by_leaf, device):
    product_code = torch.as_tensor(coarse[target], dtype=torch.long, device=device)
    product_leaf = torch.as_tensor(leaf[target], dtype=torch.long, device=device)
    for epoch in range(epochs):
        model.train()
        accumulated = 0.
        order = rng.permutation(len(target))
        for t in range(0, len(target), 192):
            batch = order[t:t+192]
            tokens = token[batch]
            tokens = tokens.masked_fill(torch.rand(tokens.shape, device=device) < .18, 0)
            with torch.autocast("cuda", dtype=torch.float16):
                first, second, local = model(tokens)
            prefix, terminal = product_code[batch], product_leaf[batch]
            other = np.vstack([rng.choice(by_leaf[i], 16) for i in leaf[target[batch]]])
            similarity = torch.einsum("bd,bkd->bk", local, vectors[other])
            similarity = similarity.masked_fill(torch.as_tensor(other == target[batch, None], device=device), -1e3)
            positive = (local*vectors[target[batch]]).sum(1)
            within = torch.cat((positive[:, None], similarity), dim=1)*9
            loss = F.cross_entropy(first, prefix)+F.cross_entropy(second.masked_fill(~allowed[prefix], -1e4), terminal)
            loss += .36*F.cross_entropy(second, terminal)+.42*F.cross_entropy(within, torch.zeros_like(prefix))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            accumulated += float(loss.detach())*len(batch)
        print(phase, "epoch", epoch+1, "address loss", round(accumulated/len(target), 4), flush=True)


@torch.inference_mode()
def retrieve(model, review, addresses, device):
    _, leaf, parent, vectors = addresses
    packed = padded_terms(review, 42)+1
    available = torch.as_tensor(parent[None, :] == np.arange(COARSE)[:, None], device=device)
    leaf_index = torch.as_tensor(leaf, dtype=torch.long, device=device)
    leaf_parent = torch.as_tensor(parent, dtype=torch.long, device=device)
    leaf_size = torch.as_tensor(np.bincount(leaf, minlength=len(parent)).clip(min=1), device=device).log()
    embedding = torch.as_tensor(vectors, device=device)
    result = {name: np.empty((len(packed), 300), np.int32) for name in METHODS}
    scores = {name: np.empty((len(packed), 300), np.float32) for name in METHODS}
    model.eval()
    for lo in range(0, len(packed), 128):
        hi = min(lo+128, len(packed))
        query = torch.as_tensor(packed[lo:hi], device=device)
        with torch.autocast("cuda", dtype=torch.float16):
            first, second, local = model(query)
        coarse = F.log_softmax(first, dim=1)
        grouped = second[:, None, :].masked_fill(~available[None], -1e4).logsumexp(2)
        log_leaf = coarse[:, leaf_parent]+second-grouped[:, leaf_parent]-.72*leaf_size
        code = log_leaf[:, leaf_index]
        signal = {"address": code, "address_and_residual": code+2.2*(local @ embedding.T)}
        for method, predicted in signal.items():
            value = predicted.float().cpu().numpy()
            rank = top(value, 300)
            result[method][lo:hi] = rank
            scores[method][lo:hi] = np.take_along_axis(value, rank, axis=1)
    return result, scores


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(9001)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("Use the existing local CUDA environment")
    device = torch.device("cuda")
    gold, qids, data = benchmark()
    paired, nfit, review, _, _, _ = inputs(qids)
    if not np.array_equal(paired[nfit:], gold) or np.intersect1d(paired[:nfit], gold).size:
        raise ValueError("Catalog address learning must exclude all held products")
    addresses = address_book(qids)
    model, train_seconds = fit_decoder(review, paired, nfit, addresses, device)
    start = time.perf_counter()
    ranks, scores = retrieve(model, review[nfit:], addresses, device)
    elapsed = time.perf_counter()-start
    retained = ranks_of(data["retained"], gold)
    with np.load(V68 / "predictions.npz") as plus, np.load("outputs/v88_supervised_title_reconstruction/predictions.npz") as lexical:
        if not all(np.array_equal(z["qids"], qids) for z in (plus, lexical)):
            raise ValueError("Address decoding cannot compare to predictions from other queries")
        prior_route = ranks_of(lexical["catalog_ranking"], gold)
        logs, diffs = [], []
        for method, products in ranks.items():
            rank = ranks_of(products, gold)
            new = (retained > 300) & (rank <= 300)
            for view in PARTITIONS:
                existing = ranks_of(plus[f"{view}_v68_reference_only_pool"], gold)
                key = "v90_"+method
                entry = describe(key, rank, 300, existing, view, "standalone", COMMAND)
                entry.update(baseline_version="v68", new_outside_retained=int(new.sum()),
                             new_outside_retained_and_v88=int((new & (prior_route > 300)).sum()),
                             oracle_r300=float(((retained <= 300) | (rank <= 300)).mean()),
                             train_seconds=train_seconds, inference_seconds=elapsed)
                logs.append(entry)
                diffs.append((key, view, qids, existing, rank))
            print(method, "R@10/100/300", *(f"{(rank <= k).mean():.5f}" for k in (10,100,300)),
                  "outside retained", int(new.sum()), "distinct from v88", int((new & (prior_route > 300)).sum()), flush=True)
    (OUT / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(OUT / "catalog_ranks.npz", qids=qids, **ranks, **{f"{name}_scores": raw for name, raw in scores.items()})
    append_errors(diffs)
    update_experiments(logs)


if __name__ == "__main__":
    main()

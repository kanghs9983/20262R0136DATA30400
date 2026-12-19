"""Run a full-catalog address and descriptor search with a literal evidence channel."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from torch.nn import functional as F

from expanded_candidate_union import append_errors
from hierarchical_catalog_retrieval import COARSE, address_book, fit_decoder
from indexed_source_attribution import OUT as V68
from lexical_matching_eval import PARTITIONS, benchmark
from lexical_residual import TOKEN, validation
from lexical_translation import inputs, padded_terms
from main import queries, top, words
from retrieval_audit import describe, ranks_of, update_experiments
from supervised_title_reconstruction import get_model

OUT = Path("outputs/v91_catalog_address_search")
STRICT = Path("outputs/v91_strict_catalog_address_search")
COMMAND = "cache/context-env/Scripts/python.exe -B catalog_address_search.py"
METHODS = ("literal_control", "address_descriptor", "full_search")


@torch.inference_mode()
def search(decoder, title_model, background, review, title, addresses, literal_doc, literal_query, device):
    _, leaf, parents, residual = addresses
    descriptors = normalize(title, norm="l1").tocsr()
    codes = torch.as_tensor(leaf, dtype=torch.long, device=device)
    ancestors = torch.as_tensor(parents, dtype=torch.long, device=device)
    allowed = torch.as_tensor(parents[None, :] == np.arange(COARSE)[:, None], device=device)
    sizes = torch.as_tensor(np.bincount(leaf, minlength=len(parents)).clip(min=1), device=device).log()
    vectors = torch.as_tensor(residual, device=device)
    freq = torch.as_tensor(background, device=device)
    packed = padded_terms(review, 42)+1
    out = {k: np.empty((len(packed), 300), np.int32) for k in METHODS}
    raw = {k: np.empty((len(packed), 300), np.float32) for k in METHODS}
    decoder.eval()
    title_model.eval()
    for lo in range(0, len(packed), 80):
        hi = min(len(packed), lo+80)
        batch = torch.as_tensor(packed[lo:hi], device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.float16):
            coarse, leaf_logits, local = decoder(batch)
            title_logits = title_model(batch)
        group_mass = leaf_logits[:, None, :].masked_fill(~allowed[None], -1e4).logsumexp(2)
        leaf_log_p = F.log_softmax(coarse, 1)[:, ancestors]+leaf_logits-group_mass[:, ancestors]-sizes
        address = (leaf_log_p[:, codes]+np.log(len(leaf))).clamp(-3, 3).cpu().numpy()
        detail = (local @ vectors.T).cpu().numpy()
        word = (F.log_softmax(title_logits, 1)-freq.log()).clamp(0, 10).cpu().numpy()
        appearance = np.asarray(descriptors @ word.T).T
        literal = (literal_query[lo:hi] @ literal_doc).toarray()
        generated = .60*address+.72*detail+.36*appearance
        values = {"literal_control": literal, "address_descriptor": generated,
                  "full_search": .35*address+.48*detail+.28*appearance+5.2*literal}
        for key, value in values.items():
            rank = top(value, 300)
            out[key][lo:hi], raw[key][lo:hi] = rank, np.take_along_axis(value, rank, axis=1)
        if hi % 1600 == 0:
            print("Independent full catalog search", hi, "/", len(packed), flush=True)
    return out, raw


def main(strict):
    root = STRICT if strict else OUT
    root.mkdir(parents=True, exist_ok=True)
    command = COMMAND+(" --catalog-pretrained" if strict else "")
    version = "v91_strict" if strict else "v91"
    if not torch.cuda.is_available():
        raise RuntimeError("Use the existing local CUDA environment")
    device = torch.device("cuda")
    torch.set_num_threads(4)
    gold, qids, data = benchmark()
    paired, nfit, review, _, title, _ = inputs(qids)
    if np.intersect1d(paired[:nfit], gold).size or not np.array_equal(paired[nfit:], gold):
        raise ValueError("Catalog search uses a different held split")
    address = address_book(qids)
    checkpoint = Path("outputs/v92_catalog_pretrained_addresses/decoder.pt") if strict else None
    if strict and not checkpoint.exists():
        raise ValueError("Finish the catalog-pretrained decoder before the strict search")
    decoder, _ = fit_decoder(review, paired, nfit, address, device, checkpoint=checkpoint)
    title_model, prior, _ = get_model(review, title, paired, nfit, device)
    catalog, _, _, validation_reviews, ordered = validation()
    if not np.array_equal(qids, ordered):
        raise ValueError("Literal search uses another review order")
    started = time.perf_counter()
    vocabulary = TfidfVectorizer(ngram_range=(1, 2), token_pattern=TOKEN, max_features=100000, min_df=2,
                                 max_df=.30, sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    documents = vocabulary.fit_transform(words(product["title"]) for product in catalog).T.tocsr()
    query = vocabulary.transform(queries(validation_reviews))
    ranks, scores = search(decoder, title_model, prior, review[nfit:], title, address, documents, query, device)
    elapsed = time.perf_counter()-started
    old_ranks = ranks_of(data["retained"], gold)
    logs, pairs = [], []
    with np.load(V68 / "predictions.npz") as incumbent, \
         np.load("outputs/v88_supervised_title_reconstruction/predictions.npz") as v88, \
         np.load("outputs/v38_lexical_translation/full_catalog.npz") as v38:
        if not all(np.array_equal(z["qids"], qids) for z in (incumbent, v88, v38)):
            raise ValueError("Independent search audit uses a different benchmark")
        ever = (ranks_of(v88["catalog_ranking"], gold) <= 300) | (ranks_of(v38["ranking"], gold) <= 300)
        for method, predictions in ranks.items():
            actual = ranks_of(predictions, gold)
            hit = actual <= 300
            new = (old_ranks > 300) & hit
            for name in PARTITIONS:
                key = version+"_"+method
                before = ranks_of(incumbent[f"{name}_v68_reference_only_pool"], gold)
                result = describe(key, actual, 300, before, name, "standalone", command)
                result.update(baseline_version="v68", new_outside_retained=int(new.sum()),
                              beyond_earlier_generation=int((new & ~ever).sum()),
                              oracle_r300=float(((old_ranks <= 300) | hit).mean()), inference_seconds=elapsed)
                logs.append(result)
                pairs.append((key, name, qids, before, actual))
            print(method, "R@10/100/300", *(f"{(actual <= k).mean():.5f}" for k in (10,100,300)),
                  "outside retained", int(new.sum()), "also outside v38 and v88", int((new & ~ever).sum()), flush=True)
    (root / "metrics.json").write_text(json.dumps(logs, indent=2)+"\n", encoding="utf-8")
    np.savez_compressed(root / "catalog_ranks.npz", qids=qids, **ranks, **{f"{k}_scores": v for k, v in scores.items()})
    append_errors(pairs)
    update_experiments(logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-pretrained", action="store_true")
    main(parser.parse_args().catalog_pretrained)

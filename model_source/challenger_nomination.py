"""v205. Learn to nominate difficult products using two reviews unseen at mining time."""

import json
from pathlib import Path
import time

import numpy as np
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from wide_title_plan import OUT as WIDE, SOURCE, digest


OUT = Path("outputs/v205_nomination")
FIT = Path("outputs/v203_reference_distillation")
SEED = 304205
VIEWS = ("main", "alternate")


def words(tokens, width):
    n, length = tokens.shape
    matrix = sparse.csr_matrix((np.ones(tokens.size, np.float32), tokens.ravel(),
                                np.arange(0, tokens.size + 1, length)), shape=(n, width))
    matrix.sum_duplicates()
    return matrix


def retrieve(query, docs, allowed, size):
    bank = docs[allowed].T.tocsr()
    candidates = []
    for start in range(0, query.shape[0], 96):
        scores = (query[start:start + 96] @ bank).toarray()
        selected = np.argpartition(-scores, size, axis=1)[:, :size]
        order = np.argsort(-np.take_along_axis(scores, selected, 1), axis=1, kind="stable")
        candidates.append(allowed[np.take_along_axis(selected, order, 1)])
    return np.concatenate(candidates)


def matched_values(query, documents, candidates):
    # Gather only the selected products from each sparse dot product.
    order = np.repeat(np.arange(len(candidates)), candidates.shape[1])
    matched = documents[candidates.ravel()].multiply(query[order])
    return np.asarray(matched.sum(1)).reshape(candidates.shape)


def features(review, fields, candidates):
    # Two reviews have not influenced the mining score. Keep their signals separate.
    three = normalize(sum(review[:3]))
    two = normalize(sum(review[3:]))
    full = normalize(three + two)
    repeat = sum(r.sign() for r in review)
    repeat.data[repeat.data < 2] = 0
    repeat.eliminate_zeros()
    repeated = normalize(full.multiply(repeat).tocsr())
    blocks = []
    for docs in fields:
        union = matched_values(full, docs, candidates)
        support = matched_values(repeated, docs, candidates)
        a = matched_values(three, docs, candidates)
        b = matched_values(two, docs, candidates)
        individual = np.stack([matched_values(r, docs, candidates) for r in review], axis=-1)
        sorted_scores = np.sort(individual, axis=-1)
        blocks.extend([union, support, a, b, a * b, np.minimum(a, b), individual.mean(2),
                       individual.std(2), (individual > 0).sum(2), sorted_scores[:, :, -1],
                       sorted_scores[:, :, -2], sorted_scores[:, :, 2], sorted_scores[:, :, 0]])
    return np.stack(blocks, axis=-1).astype(np.float32)


def make_features(review, fields, candidates):
    chunks = []
    for start in range(0, len(candidates), 160):
        sl = slice(start, start + 160)
        # Restrict each block to the union of its requested IDs.
        subset, inverse = np.unique(candidates[sl], return_inverse=True)
        chunks.append(features([r[sl] for r in review], [d[subset] for d in fields],
                               inverse.reshape(candidates[sl].shape)))
    return np.concatenate(chunks)


def prepare():
    OUT.mkdir(exist_ok=True)
    start = time.perf_counter()
    token_file = Path("outputs/v102_long_cross/training_tokens.npz")
    mapping = Path("outputs/v128_transfer/local_mapping.npz")
    assert digest(mapping) == json.loads((mapping.parent / "manifest.json").read_bytes())["local_mapping_sha256"]
    with (np.load(token_file) as src, np.load(FIT / "fit_split.npz") as split,
          np.load(SOURCE / "request.npz") as request, np.load(SOURCE / "plan.npz") as plan,
          np.load(mapping) as m, np.load(WIDE / "plan.npz") as wide):
        assert request["checkpoint_fit_sha"].item() == digest(token_file)
        assert np.array_equal(plan["qids"], wide["qids"])
        perm = m["catalog_permutation"]
        catalog = np.argsort(perm)
        rows = np.sort(np.r_[split["teacher_rows"], split["student_rows"]])
        order = split["order"][rows]
        target = catalog[src["target"][rows]]
        dev_gold = catalog[src["dev_target"]]
        assert not np.intersect1d(target, np.r_[dev_gold, plan["gold"]]).size
        fit = src["train_reviews"][rows[:, None], order]
        dev = src["dev_reviews"]
        held = request["review"][len(request["fit"]):len(request["fit"]) + len(plan["gold"])]
        count = len(src["idf"])
        docs = words(src["document"][perm], count)
        title = words(src["title"][perm], count)
        tfidf = TfidfTransformer(sublinear_tf=True).fit(docs)
        frequent = np.bincount(docs.indices, minlength=count) > .12 * len(perm)
        frequent[src["special"]] = True
        tfidf.idf_ = np.where(frequent, 0, tfidf.idf_).astype(np.float32)
        fields = [tfidf.transform(docs), tfidf.transform(title)]
        bank = normalize(fields[0] + fields[1])
        for name, tokens in (("fit", fit), ("development", dev), ("held", held)):
            path = OUT / (name + ".npz")
            if path.exists():
                continue
            reviews = [tfidf.transform(words(tokens[:, i], count)) for i in range(5)]
            if name == "held":
                items = np.column_stack([wide[v + "_items"][:, :, 2:].swapaxes(1, 2).reshape(len(tokens), -1)
                                         for v in VIEWS])
                items = np.column_stack((items, plan["items"].transpose(1, 0, 2).reshape(len(tokens), -1)))
                # Compute shared query/product pairs once across views.
                unique = [np.unique(r[r >= 0]) for r in items]
                candidates = np.zeros((len(items), max(map(len, unique))), np.int32)
                for i, products in enumerate(unique):
                    candidates[i, :len(products)] = products
                extra = {"qids": plan["qids"], "sizes": np.array(list(map(len, unique)))}
            else:
                allowed = target if name == "fit" else np.arange(len(perm))
                shortlist = OUT / (name + "_shortlist.npy")
                if not shortlist.exists():
                    np.save(shortlist, retrieve(normalize(sum(reviews[:3])), bank, allowed, 40))
                candidates = np.load(shortlist)
                extra = {"gold": target if name == "fit" else dev_gold}
            x = make_features(reviews, fields, candidates)
            np.savez_compressed(path, candidates=candidates, x=x, **extra)
            print(name, x.shape, round(time.perf_counter() - start, 1), flush=True)


def train():
    start = time.perf_counter()
    with np.load(OUT / "fit.npz") as z:
        y = z["candidates"] == z["gold"][:, None]
        x = z["x"]
        # Boost examples where the first three reviews alone fail to nominate the target.
        hard = y.any(1) & ~y[:, :6].any(1)
        weights = np.broadcast_to(1. + 2. * hard[:, None], y.shape)
        model = LGBMClassifier(n_estimators=120, learning_rate=.065, num_leaves=23, min_child_samples=80,
                               reg_lambda=8., n_jobs=4, verbosity=-1, random_state=SEED)
        model.fit(x.reshape(-1, x.shape[-1]), y.ravel().astype(int), sample_weight=weights.ravel())
        model.booster_.save_model(str(OUT / "nominator.txt"))
        stats = dict(train_queries=len(y), fit_available=int(y.any(1).sum()), hard=int(hard.sum()),
                     train_seconds=time.perf_counter() - start)
    for name in ("development", "held"):
        with np.load(OUT / (name + ".npz")) as z:
            x, candidates = z["x"], z["candidates"]
            logits = model.booster_.predict(x.reshape(-1, x.shape[-1]), raw_score=True, num_threads=4).reshape(candidates.shape)
            if name == "development":
                order = np.argsort(-logits, axis=1)
                match = candidates == z["gold"][:, None]
                before, after = match[:, :6].any(1), np.take_along_axis(match, order[:, :6], 1).any(1)
                lexical = np.argsort(-(x[:, :, 0] + x[:, :, 13]), axis=1)
                stats.update(dev_queries=len(match), dev_available=int(match.any(1).sum()),
                             dev_five_lexical=int(np.take_along_axis(match, lexical[:, :6], 1).any(1).sum()),
                             dev_base=int(before.sum()), dev_selected=int(after.sum()),
                             dev_new=int((after & ~before).sum()), dev_lost=int((before & ~after).sum()))
            else:
                np.savez_compressed(OUT / "proposal_scores.npz", qids=z["qids"], sizes=z["sizes"],
                                    items=candidates, logits=logits)
    (OUT / "fit.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    print(stats, flush=True)


if __name__ == "__main__":
    prepare()
    train()

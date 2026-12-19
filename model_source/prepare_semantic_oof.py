"""v211. Permuted, orderless features only. Keep evaluation targets and IDs local."""
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from wide_title_plan import OUT as WIDE, SOURCE, digest

OUT = Path("outputs/v211_semantic_oof")
FIT = Path("outputs/v209_oof_rivals")
SEED = 304211


def counts(x, width):
    return csr_matrix((np.ones(x.size, np.float32), x.ravel(), np.arange(0, x.size+1, x.shape[1])),
                      shape=(len(x), width))


def compact(matrix, weights, perm, size):
    matrix = matrix.multiply(weights).tocsr()
    matrix.eliminate_zeros()
    indices = np.zeros((matrix.shape[0], size), np.uint16)
    values = np.zeros_like(indices, dtype=np.float16)
    for row, (a, b) in enumerate(zip(matrix.indptr[:-1], matrix.indptr[1:])):
        top = np.argsort(-matrix.data[a:b], kind="stable")[:size] + a
        indices[row, :len(top)] = perm[matrix.indices[top]]
        values[row, :len(top)] = matrix.data[top]
    assert np.isfinite(values).all()
    return indices, values


def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT / "semantic.npz").exists():
        return
    rng = np.random.default_rng(SEED)
    token = OUT.parent / "v102_long_cross/training_tokens.npz"
    with (np.load(token) as src, np.load(SOURCE/"plan.npz") as p, np.load(SOURCE/"request.npz") as request,
          np.load(FIT/"mined.npz") as mined, np.load(WIDE/"plan.npz") as wide,
          np.load(OUT.parent/"v128_transfer/local_mapping.npz") as mp,
          np.load(OUT.parent/"v203_reference_distillation/fit_split.npz") as split):
        assert request["checkpoint_fit_sha"].item() == digest(token)
        assert np.array_equal(p["qids"], wide["qids"]) and np.array_equal(p["gold"], wide["gold"])
        perm = mp["catalog_permutation"]
        rows = np.sort(np.r_[split["teacher_rows"], split["student_rows"]])
        train, folds = mined["target"], mined["fold"]
        assert np.array_equal(perm[train], src["target"][rows])
        assert len(np.unique(train)) == len(train)
        assert not np.intersect1d(perm[train], np.r_[perm[p["gold"]],src["dev_target"]]).size
        held = request["review"][len(request["fit"]):len(request["fit"])+len(p["gold"])]
        reviews = np.concatenate((src["train_reviews"][rows], held))
        assert reviews.shape[1] == 5
        vocab = len(src["idf"])
        remap = 1 + rng.permutation(vocab)
        docs, title = counts(src["document"], vocab), counts(src["title"], vocab)
        docs.sum_duplicates()
        title.sum_duplicates()
        weights = np.log1p(50000 / (1. + np.bincount(docs.indices, minlength=vocab))).astype(np.float32)
        weights[weights < 1.95] = 0.
        weights[src["special"]] = 0.
        # Downweight very rare subwords and reward independent review support.
        weights = np.minimum(weights, 7.) ** .72
        field = docs.sign() + .85 * title.sign()
        d, dw = compact(field, weights, remap, 64)
        freq = sum(counts(reviews[:, j], vocab).sign() for j in range(5))
        freq.data = 1. + 1.45 * np.log(freq.data)
        q, qw = compact(freq, weights, remap, 144)
        # Training targets are anonymous catalog row offsets. No held labels leave the local plan.
        np.savez_compressed(OUT/"local.npz", perm=perm, gold=p["gold"], qids=p["qids"], remap=remap)
        np.savez_compressed(OUT/"semantic.npz", d=d, dw=dw, q=q, qw=qw,
                            train=perm[train], fold=folds, vocab=vocab+1)
        print("fit / held / catalog",len(train), len(held), len(d), "bytes",(OUT/"semantic.npz").stat().st_size)


if __name__ == "__main__":
    prepare()

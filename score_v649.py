"""Apply the released four-channel v649 adjustment to the v586 base and origin signal."""
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

FOLDER = Path(__file__).resolve().parent / "assets" / "upstream"


def reconstruct(indexed):
    def array(name, key="x"):
        with np.load(FOLDER / (name + ".npz"), allow_pickle=False) as z:
            return z[key]

    beta = array("beta", "beta")
    score = array("before_price") + array("origin")
    channels = [array(name) for name in ("drift", "clock", "regime", "lexical")]
    for start in range(0, len(score), 384):
        sl = slice(start, start + 384)
        k = indexed[sl]
        z = score[sl]
        x = np.stack([v[sl] for v in channels], 2)
        raw = z + np.where(k[:, :, None], 0., x) @ beta
        # Preserve the log mass of the candidates without reference reviews.
        a = logsumexp(np.where(k, -np.inf, z), 1, keepdims=True)
        b = logsumexp(np.where(k, -np.inf, raw), 1, keepdims=True)
        a[~np.isfinite(a)] = 0.
        b[~np.isfinite(b)] = 0.
        score[sl] = np.where(k, z, raw + a - b)
    return score


if __name__ == "__main__":
    with np.load(FOLDER.parent / "model/market.npz") as m:
        result = reconstruct(m["known"][m["candidate"]])
    with np.load(FOLDER.parent / "model/pre_competition.npz") as ref:
        np.testing.assert_allclose(result, ref["score"], rtol=1e-12, atol=1e-12)
    print("PASS reconstructed all", result.size, "pre-competition scores")

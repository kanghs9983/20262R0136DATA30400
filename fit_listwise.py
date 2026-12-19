"""Refit the released choice_fusion listwise model on its development design."""
import argparse
from pathlib import Path
import random
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def train(x, match):
    fit = match.any(1)
    a, m = x[fit].astype("d"), match[fit]

    def objective(beta):
        s = a @ beta
        return (logsumexp(s, axis=1).sum() - s[m].sum() + 4 * beta @ beta,
                np.einsum("ij,ijk->k", softmax(s, axis=1) - m, a) + 8 * beta)

    sol = minimize(objective, np.zeros(a.shape[2]), jac=True, method="L-BFGS-B")
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/listwise.npz"))
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    folder = Path(__file__).resolve().parent / "assets/retrieval"
    with np.load(folder / "development.npz") as z:
        beta = train(z["x"], z["match"])
    with np.load(folder / "ranker.npz") as z:
        delta = np.abs(z["beta"] - beta).max()
        print("Listwise ranker max absolute coefficient difference:", delta)
        np.testing.assert_allclose(z["beta"], beta, rtol=1e-5, atol=1e-6)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.out.exists():
        with np.load(args.out) as z:
            np.testing.assert_array_equal(z["beta"], beta)
    else:
        with args.out.open("xb") as fp:
            np.savez(fp, beta=beta)

"""Fit the two original buyer projections from the portable training features."""
from pathlib import Path
import argparse
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file, load_file
from predict_mean import sha256

MODEL = Path(__file__).resolve().parent / "assets" / "model"
MODES = ("real", "expanded")
TRAIN_SHA = "5f2b410184aad5b35127a01a6ff393df3e6738960da3124f887dcac0f90c5b5f"
SEED = 304149  # the actual historical head seed


def configure():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def projection():
    return nn.Sequential(nn.Linear(1024, 64, bias=False), nn.Linear(64, 1024, bias=False))


@torch.inference_mode()
def transform(buyers, path):
    layer = projection()
    layer.load_state_dict(load_file(str(path), device="cpu"))
    layer.eval()
    chunks = torch.from_numpy(buyers).split(512)
    return np.concatenate([F.normalize(x + layer(x), dim=2).mean(1).numpy() for x in chunks])


def fit(mode, leaf, users, doc, ns):
    # leaf384_head.train with the product bank already indexed by training row.
    torch.manual_seed(SEED)
    model = projection()
    nn.init.zeros_(model[1].weight)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    use = leaf[:ns] if mode == "real" else leaf
    groups = [np.flatnonzero(use == label) for label in np.unique(use)]
    plan = sorted((g for g in groups if len(g) > 1), key=len)
    optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.02)
    for epoch in range(4):
        for step in rng.permutation((len(plan) + 15) // 16):
            ix = np.concatenate(plan[16 * step:16 * step + 16])
            live = torch.tensor(leaf[ix, None] == leaf[ix][None])
            v = users[ix]
            q = F.normalize(v + model(v), dim=-1)
            logits = (16. * (q @ doc[ix].T)).masked_fill(~live[:, None, :], -1.e6)
            target = torch.arange(len(ix)).repeat_interleave(5)
            loss = F.cross_entropy(logits.flatten(0, 1), target)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
            optim.step()
        print(mode, "epoch", epoch + 1, flush=True)
    return model.state_dict()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=Path("cache/mean_train.npz"))
    parser.add_argument("--out", type=Path, default=Path("outputs/rebuilt_heads"))
    args = parser.parse_args()
    if not args.features.is_file() or sha256(args.features) != TRAIN_SHA:
        parser.error("Expected the private mean_train.npz from the artifact manifest")
    configure()
    with np.load(args.features, allow_pickle=False) as data:
        leaf, ns = data["leaf"], int(data["ns"])
        users, doc = torch.from_numpy(data["users"]), torch.from_numpy(data["doc"])
    args.out.mkdir(exist_ok=True, parents=True)
    for mode in MODES:
        path = args.out / (mode + ".safetensors")
        if path.exists():
            raise FileExistsError(f"Choose a fresh --out directory to protect {path}")
        state = fit(mode, leaf, users, doc, ns)
        save_file(state, str(path))
        ref = load_file(str(MODEL / path.name))
        delta = max((ref[k] - v).abs().max().item() for k, v in state.items())
        print(mode, "max absolute weight difference from archived tensors", delta)


if __name__ == "__main__":
    main()

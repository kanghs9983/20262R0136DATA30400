"""Local E5-large v1 text forward pass, starting from the released v649 menu."""
from pathlib import Path
import os
import json
import argparse
import numpy as np
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("RAYON_NUM_THREADS", "4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from tokenizers import Tokenizer, BertWordPieceTokenizer
from transformers import BertConfig, BertModel
from sklearn.preprocessing import normalize
from reproduce import MODEL, menus, heads, sha256
from train_heads import configure

REVISION = "4dc6d853a804b9c8886ede6dda8a073b7dc08a81"
FILES = {
    "config.json": "d960925459889922fd6b3078e05d89c5b0fadd0018d26421699066cdd98bfb3a",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "tokenizer.json": "5fd1c882abbd30517dced455a2c9768945ec726b96727927e4959348d9de550b",
    "model.safetensors": "93e04bd3ec4911982905395e3c48ee739ddb8aa88380b8ce27f1fd20bfa5fa8e",
}


def words(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(words(value.get(k)) for k in
                        ("title", "text", "review_text", "body", "summary", "reviewText"))
    return " ".join(map(words, value)) if isinstance(value, list) else ""


def tokenize(folder, rows, docs):
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    wp = BertWordPieceTokenizer(str(folder / "vocab.txt"), lowercase=True)

    def allocate(n, length, role):
        x = np.zeros((n, length), dtype="i")
        x[:, :3] = tok.encode(role + ": ").ids[:-1]
        return x

    def put(row, pieces):
        row[3:3 + len(pieces)] = pieces
        row[3 + len(pieces)] = 102

    actual = allocate(5 * len(rows), 96, "query")
    historic = actual.copy()
    for j in range(0, len(rows), 200):
        batch = [r["text"] for p in rows[j:j+200] for r in p["reviews"]]
        for i, p in enumerate(tok.encode_batch(batch, add_special_tokens=False), 5*j):
            put(actual[i], [v for v in p.ids if v > 103][:92])
        for i, p in enumerate(wp.encode_batch(batch), 5*j):
            put(historic[i], [v for v in p.ids[1:95] if v > 103][:92])
    short = allocate(len(docs), 144, "passage")
    long = allocate(len(docs), 384, "passage")
    for j in range(0, len(docs), 256):
        fields = [[words(d[k]) for k in ("title", "store", "features", "description")]
                  for d in docs[j:j+256]]
        titles = wp.encode_batch([" [SEP] ".join(f[:2]) for f in fields])
        bodies = wp.encode_batch([" [SEP] ".join(f[2:]) for f in fields])
        full = tok.encode_batch([" [SEP] ".join(f) for f in fields], add_special_tokens=False)
        for i, (t, b, f) in enumerate(zip(titles, bodies, full), j):
            parts = []
            for src in (t.ids[1:55], b.ids[1:111]):
                clean = [v for v in src if v > 103]
                if clean:
                    parts.extend(clean + [102])
            put(short[i], parts[:-1][:140])
            put(long[i], [v for v in f.ids if v > 103 or v == 102][:380])
    return historic, actual, short, long


class Residual(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.a = nn.Linear(1024, 16, bias=False, device="cuda")
        self.b = nn.Linear(16, 1024, bias=False, device="cuda")
        nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.original(x) + self.b(self.a(x.float())).to(x.dtype)


def backbone(folder):
    cfg = BertConfig.from_json_file(str(folder / "config.json"))
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        net = BertModel(cfg)
    weights = load_file(str(folder / "model.safetensors"), device="cpu")
    pos = weights.pop("embeddings.position_ids")
    net.load_state_dict(weights, strict=True, assign=True)
    net.embeddings.position_ids = pos
    net.embeddings.token_type_ids = torch.zeros_like(pos)
    return net.requires_grad_(False).eval().to("cuda", dtype=torch.float16)


def attach(net):
    for i in (0, 3, 6, 9, 12, 15, 18, 21, 23):
        attn = net.encoder.layer[i].attention.self
        attn.query, attn.value = Residual(attn.query), Residual(attn.value)


def load_adapter(net, name):
    adapter = load_file(str(MODEL / (name + ".safetensors")))
    params = {k: v for k, v in net.named_parameters() if v.requires_grad}
    if params.keys() != adapter.keys():
        raise ValueError("Adapter does not match the pinned encoder")
    for k, v in params.items():
        v.copy_(adapter[k])


def embed(net, tokens):
    width = (int(np.count_nonzero(tokens, axis=1).max()) + 7) // 8 * 8
    ids = torch.as_tensor(tokens[:, :width], device="cuda", dtype=torch.long)
    valid = ids.ne(0)
    bias = (~valid[:, None, None, :]).half() * torch.finfo(torch.float16).min
    x = net.embeddings(input_ids=ids)
    for layer in net.encoder.layer:
        x = layer(x, attention_mask=bias)[0]
    return F.normalize((x.float() * valid.unsqueeze(2)).sum(1))


def buyers(net, historic, current, center):
    lengths = np.count_nonzero(historic, 1)
    order = np.argsort(lengths, kind="stable")
    out = np.empty((len(order), 1024), "f")
    for start in range(0, len(order), 1024):
        idx = order[start:start+1024]
        n = max(1, 6144 // int(lengths[idx[-1]]))
        for j in range(0, len(idx), n):
            ix = idx[j:j+n]
            ids = torch.as_tensor(historic[ix, :lengths[ix[-1]]], device="cuda")
            mask = ids.ne(0)
            h = net(input_ids=ids, attention_mask=mask.long()).last_hidden_state
            avg = (h.float() * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True)
            out[ix] = F.normalize(avg).half().cpu().numpy()
    out = normalize(out)
    attach(net)
    repair = np.flatnonzero((historic != current).any(1))
    for j in range(0, len(repair), 16):
        ix = repair[j:j+16]
        out[ix] = embed(net, current[ix]).cpu().numpy()
    out -= center
    out /= np.linalg.norm(out, axis=1, keepdims=True).clip(1.e-7)
    return out.reshape(-1, 5, 1024)


def gallery(net, tokens, center, name):
    load_adapter(net, name)
    mu = torch.as_tensor(center, device="cuda")
    order = np.argsort(np.count_nonzero(tokens, axis=1), kind="stable")
    out = np.empty((len(tokens), 1024), "f")
    for j in range(0, len(order), 16):
        ix = order[j:j+16]
        out[ix] = F.normalize(embed(net, tokens[ix]) - mu).cpu().numpy()
    return out


@torch.inference_mode()
def run(args):
    configure()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the E5 text encoder")
    for name, digest in FILES.items():
        if sha256(args.model / name) != digest:
            raise ValueError("Incorrect E5-large v1 file: " + name)
    with np.load(MODEL / "calibration.npz") as a:
        for k in ("catalog", "test_queries"):
            if sha256(args.data / (k + ".json")) != str(a[k + "_sha256"]):
                raise ValueError("Incorrect input: " + k)
        mu, bank = a["buyers"], a["sellers"]
    menu = menus()
    n = 8 if args.probe else len(menu["pool"])
    menu = {k: v[:n] for k, v in menu.items()}
    ids = np.unique(menu["pool"][menu["live"]])
    rows = json.loads((args.data / "test_queries.json").read_bytes())[:n]
    catalog = json.loads((args.data / "catalog.json").read_bytes())
    hist, current, short, long = tokenize(args.model, rows, [catalog[i] for i in ids])
    del catalog, rows
    print("Queries and active products", n, len(ids), flush=True)
    net = backbone(args.model)
    x = buyers(net, hist, current, mu)
    print("Buyer vectors ready", flush=True)
    short_x = gallery(net, short, bank, "seller144")
    long_x = gallery(net, long, bank, "seller384")
    payload = dict(ids=ids, buyer=x, short=short_x, long=long_x)
    if args.probe:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            target = Path(folder) / "probe.npz"
            np.savez(target, **payload)
            result = heads(target, MODEL, menu)
        with np.load(MODEL / "channel_scores.npz") as ref:
            for k, a in result.items():
                delta = np.abs(a - ref[k][:n])[menu["live"]]
                print(k, "mean/max absolute similarity differences", delta.mean(), delta.max())
                np.testing.assert_allclose(a, ref[k][:n], atol=.002, rtol=0)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as out:
            np.savez(out, **payload)
        print("Private feature file", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("cache") / REVISION)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--probe", action="store_true", help="Compare the first eight queries only")
    parser.add_argument("--out", type=Path, default=Path("cache/reencoded.npz"))
    run(parser.parse_args())

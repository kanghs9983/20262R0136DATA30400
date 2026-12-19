"""Frozen local inference over ID-stripped task tokens. No model API calls or GPU fitting."""
import json
import time
from pathlib import Path
import numpy as np
from wide_title_plan import OUT as WIDE, SOURCE, digest

OUT = Path("outputs/v214_sparse_memory")
ROOT = Path("cache/v214")
MODELS = {
    "splade": ("naver/splade-cocondenser-ensembledistil", "49cf4c7b0db5b870a401ddf5e2669993ef3699c7",
               "pytorch_model.bin", "c16fced81589f81555499208ff7626ee28870c6dc7d4d053c552ff20f3363b0c"),
    "e5": ("intfloat/e5-small", "e272f3049e853b47cb5ca3952268c6662abda68f",
           "model.safetensors", "0e4a057e563dbc864f4b185928e7a925975bead9893c7a22c84fd224075e2031"),
}


def load_tokens():
    base = OUT.parent/"v102_long_cross/training_tokens.npz"
    with (np.load(base) as x, np.load(SOURCE/"request.npz") as r, np.load(WIDE/"plan.npz") as w,
          np.load(OUT.parent/"v128_transfer/local_mapping.npz") as m):
        assert r["checkpoint_fit_sha"].item() == digest(base)
        inv = np.argsort(m["catalog_permutation"])
        fit = inv[np.r_[x["target"], x["dev_target"]]]
        start = len(r["fit"])
        held = r["review"][start:start+len(w["gold"])]
        reviews = np.concatenate([x["train_reviews"],x["dev_reviews"],held])
        ids = np.r_[fit,w["gold"]]
        assert len(np.unique(ids)) == len(ids) == 20000
        assert (w["main_known"] & w["alternate_known"])[fit].all()
        assert not (w["main_known"] & w["alternate_known"])[w["gold"]].any()
        return ids, reviews, x["document"][m["catalog_permutation"]], x["idf"], x["special"]


def windows(reviews, idf, special):
    values = reviews.reshape(-1,reviews.shape[-1])
    selected = []
    for i in range(0,len(values),2048):
        x = values[i:i+2048]
        weight = np.sqrt(idf[x]+.15)*(x!=special[0])
        cs = np.pad(weight,((0,0),(1,0))).cumsum(1)
        idx = (cs[:,48:]-cs[:,:-48]).argmax(1)
        selected.append(np.take_along_axis(x,idx[:,None]+np.arange(48),1))
    return np.vstack(selected)


def checkpoint(name):
    from huggingface_hub import hf_hub_download
    repo,rev,weights,sha = MODELS[name]
    path = ROOT/repo.split("/")[-1]
    for f in (weights,"config.json","vocab.txt"):
        if not (path/f).exists():
            hf_hub_download(repo,f,revision=rev,local_dir=path)
    assert digest(path/weights)==sha
    original = next(Path("cache/minilm").glob("*/snapshots/*/vocab.txt"))
    assert digest(path/"vocab.txt")==digest(original)
    return path


def encode(pilot=None, folder=OUT):
    import torch
    from transformers import BertModel, BertForMaskedLM
    folder.mkdir(exist_ok=True)
    ids,rv,docs,idf,special = load_tokens()
    pad,cls,sep = map(int,special)
    query = windows(rv if pilot is None else pilot,idf,special)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    for name in ("splade","e5"):
        path = checkpoint(name)
        cls_model = BertForMaskedLM if name=="splade" else BertModel
        model = cls_model.from_pretrained(path,local_files_only=True,weights_only=True).eval()
        if device=="cuda":
            model.half()
            torch.cuda.reset_peak_memory_stats()
        model.to(device)
        vocab = (path/"vocab.txt").read_text(encoding="utf8").splitlines()
        splits = (("reviews",query),("catalog",docs[:,:64])) if pilot is None else (("pilot",query),)
        for split, data in splits:
            if name=="e5" and split=="catalog":
                continue
            prefix = [cls] if name=="splade" else [cls,vocab.index("query"),vocab.index(":")]
            stem = name+"_"+split
            # Shards allow resumption without repeating inference.
            for start in range(0,len(data),5000):
                dest = folder/f"{stem}_{start:06}.npz"
                if dest.exists():
                    continue
                t = time.perf_counter()
                block = data[start:start+5000]
                parts, indices = [], []
                order = np.argsort((block!=pad).sum(1),kind="stable")
                batch = 32 if name=="splade" else 96
                for first in range(0,len(block),batch):
                    chunk = block[order[first:first+batch]]
                    length = (chunk!=pad).sum(1)
                    tokens = np.full((len(chunk),len(prefix)+length.max()+1),pad,np.int64)
                    tokens[:,:len(prefix)] = prefix
                    tokens[:,len(prefix):-1] = chunk[:,:length.max()]
                    tokens[np.arange(len(chunk)),len(prefix)+length] = sep
                    x = torch.as_tensor(tokens,device=device)
                    mask = x.ne(pad)
                    with torch.inference_mode():
                        out = model(input_ids=x,attention_mask=mask)
                        if name=="splade":
                            # log1p(ReLU) is monotone. Max-pool before applying it.
                            logits = out.logits.masked_fill_(~mask[:,:,None],-1e4).amax(1)
                            value,index = logits.topk(96,dim=1)
                            result = value.float().relu().log1p()
                            indices.append(index.cpu().numpy().astype(np.uint16))
                        else:
                            h = out.last_hidden_state.float()*mask[:,:,None]
                            result = torch.nn.functional.normalize(h.sum(1),dim=1)
                        parts.append(result.cpu().numpy().astype(np.float16))
                value = np.vstack(parts)[np.argsort(order)]
                assert np.isfinite(value).all()
                extra = {"index":np.vstack(indices)[np.argsort(order)]} if indices else {}
                elapsed = time.perf_counter()-t
                peak = torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None
                with dest.with_suffix(".tmp").open("wb") as f:
                    np.savez_compressed(f,value=value,seconds=elapsed,peak_mib=peak or np.nan,**extra)
                dest.with_suffix(".tmp").replace(dest)
                print(stem,start+len(block),round(elapsed,1),flush=True)
        del model


if __name__=="__main__":
    encode()

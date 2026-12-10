"""Score the eligible remainder using the locked 30B adapter without retraining."""

import hashlib
import os
from pathlib import Path
import sys
import time

HERE=Path("/content/data304_qwen30")
sys.path.insert(0,str(HERE/"libs"))
os.environ["PYTORCH_CUDA_ALLOC_CONF"]="backend:cudaMallocAsync"
os.environ["USE_TF"]="0"
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from transfer_core30_worker import LowRank


@torch.inference_mode()
def run():
    with np.load("full_input.npz") as z:
        keys=z["keys"]
        expected=z["revision"].item()
        adapter_hash=z["adapter_hash"].item()
        official_sha=z["official_reviews_sha"].item() if "official_reviews_sha" in z else None
    if expected!=(HERE/"revision.txt").read_text().strip():
        raise ValueError("Wrong quantized 30B revision")
    adapter=Path("/content/data304_v128/core30/core_lora.pt")
    with adapter.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=adapter_hash:
            raise ValueError("Locked pilot adapter mismatch")
    if official_sha:
        official=Path("/content/data304_v132_official/encode/reviews.npz")
        with official.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=official_sha:raise ValueError("Wrong official inputs")
        with np.load(official) as z:reviews=z["queries"]
    else:
        with np.load("/content/data304_v128/qwen/tokens.npz") as z: reviews=z["queries"][-4000:]
    with np.load("/content/data304_v128/title/inputs.npz") as z: titles=z["title"]
    tok=Tokenizer.from_file(str(HERE/"base/tokenizer.json"))
    def ids(text):
        return tok.encode(text,add_special_tokens=False).ids
    prefix,label,question=ids("Customer reviews:\n"),ids("\nProduct: "),ids("\nDo the reviews describe this product? Answer:")
    end=tok.token_to_id("<|endoftext|>")
    qcache={}
    seq=[]
    for q,p in keys:
        if q not in qcache:
            text=reviews[q]
            boundaries=np.flatnonzero(text==end)
            if len(boundaries)!=5: raise ValueError("Five reviews required")
            offsets=np.r_[0,boundaries[:-1]+1]
            parts=[text[a:min(a+14,b)].tolist()+ids("\n") for a,b in zip(offsets,boundaries)]
            qcache[q]=prefix+[token for part in parts for token in part]+label
        title=titles[p]
        seq.append(qcache[q]+title[title>=0].tolist()+question)
    model=AutoModelForCausalLM.from_pretrained(HERE/"base",local_files_only=True,torch_dtype=torch.bfloat16,
                    device_map={"":"cuda:0"},attn_implementation="sdpa").eval().requires_grad_(False)
    last=model.model.layers[-1]
    layer=last.self_attn
    layer.q_proj=LowRank(layer.q_proj)
    layer.v_proj=LowRank(layer.v_proj)
    weights=torch.load(adapter,map_location="cpu",weights_only=True)
    params=dict(last.named_parameters())
    for name,t in weights.items():
        params[name].copy_(t)
    projection=model.lm_head.weight[ids(" Yes")[0]].float()-model.lm_head.weight[ids(" No")[0]].float()
    print("Loaded 30B with locked pilot adapter",len(keys),"pairs",flush=True)
    # Score length-sorted minibatches. The row-keyed cache makes restarts safe.
    cache=Path("partial.npz")
    raw=np.full(len(keys),np.nan,np.float32)
    if cache.exists():
        with np.load(cache) as z:
            if not np.array_equal(z["keys"],keys) or z["adapter_hash"].item()!=adapter_hash:
                raise ValueError("Partial cache differs from this evaluation")
            raw=z["raw"]
    lengths=np.array([len(row) for row in seq])
    remaining=np.flatnonzero(~np.isfinite(raw))
    order=remaining[np.argsort(lengths[remaining],kind="stable")]
    start=time.perf_counter()
    for lo in range(0,len(order),80):
        indices=order[lo:lo+80]
        lens=torch.as_tensor(lengths[indices],device="cuda")
        width=int(lens.max())
        token=torch.zeros((len(indices),width),device="cuda",dtype=torch.long)
        for j,idx in enumerate(indices): token[j,:lengths[idx]]=torch.tensor(seq[idx],device="cuda")
        mask=torch.arange(width,device="cuda")[None,:]<lens[:,None]
        h=model.model(input_ids=token,attention_mask=mask,use_cache=False).last_hidden_state
        raw[indices]=(h[torch.arange(len(indices),device="cuda"),lens-1].float()@projection).cpu().numpy()
        if lo%400==0 or lo+len(indices)==len(order):
            with open("partial.tmp","wb") as f:
                np.savez(f,keys=keys,raw=raw,adapter_hash=adapter_hash)
            Path("partial.tmp").replace(cache)
            print("Encoded locked 30B pairs",np.isfinite(raw).sum(),"/",len(keys),flush=True)
    if not np.isfinite(raw).all(): raise ValueError("Invalid full-split scores")
    with open("full.tmp","wb") as f:
        np.savez_compressed(f,keys=keys,raw=raw,adapter_hash=adapter_hash,revision=expected,
                            seconds=time.perf_counter()-start,gpu_mib=torch.cuda.max_memory_allocated()/2**20)
    Path("full.tmp").replace("full.npz")


if __name__=="__main__":
    run()

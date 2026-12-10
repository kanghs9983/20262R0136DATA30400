"""Fit LoRA inside Qwen3-30B's last decoder attention on a fixed paired pilot."""

from pathlib import Path
import json
import os
import sys
import time

ROOT=Path("/content/data304_qwen30")
sys.path.insert(0,str(ROOT/"libs"))
os.environ["PYTORCH_CUDA_ALLOC_CONF"]="backend:cudaMallocAsync"
os.environ["USE_TF"]="0"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM


class LowRank(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base=base
        self.down=nn.Linear(base.in_features,16,bias=False,device="cuda")
        self.up=nn.Linear(16,base.out_features,bias=False,device="cuda")
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        delta=self.up(self.down(x.float()))
        return self.base(x)+delta.to(x.dtype)


class PrefixDone(Exception):
    pass


def run():
    torch.manual_seed(304131)
    rng=np.random.default_rng(304131)
    start=time.perf_counter()
    if not (ROOT/"ready").exists():
        raise RuntimeError("30B checkpoint download has not finished")
    tok=Tokenizer.from_file(str(ROOT/"base/tokenizer.json"))
    local=Tokenizer.from_file("/content/data304_qwen3/tokenizer/tokenizer.json")
    if tok.get_vocab()!=local.get_vocab():
        raise ValueError("30B and 0.6B vocabularies differ")
    def ids(text):
        return tok.encode(text,add_special_tokens=False).ids
    yes,no=ids(" Yes"),ids(" No")
    if len(yes)!=1 or len(no)!=1: raise ValueError("Expected single-token answers")
    eos=tok.token_to_id("<|endoftext|>")
    prefix,label,question=ids("Customer reviews:\n"),ids("\nProduct: "),ids("\nDo the reviews describe this product? Answer:")
    with np.load("/content/data304_v128/qwen/tokens.npz") as z:
        queries=z["queries"]
        target=z["target"]
        choose=rng.choice(len(target),320,replace=False)
        negatives=np.where(np.arange(len(choose))%2,z["hard_query"][choose,0],z["hard_family"][choose,0])
        if np.any(target[choose]==negatives): raise ValueError("Positive found among training negatives")
        training=np.stack((target[choose],negatives),axis=1)
    with np.load("/content/data304_v128/title/inputs.npz") as z:
        title=z["title"]
        all_pairs=z["pairs"]
    sample=rng.choice(all_pairs.shape[1],256,replace=False)
    pilot=all_pairs[:,sample]
    eval_q=np.broadcast_to((len(queries)-all_pairs.shape[1]+sample)[None,:,None],pilot.shape)
    keys=np.vstack((np.column_stack((np.repeat(choose,2),training.ravel())),
                    np.column_stack((eval_q.ravel(),pilot.ravel()))))
    unique,inverse=np.unique(keys,axis=0,return_inverse=True)
    train_rows=inverse[:len(choose)*2].reshape(-1,2)
    eval_rows=inverse[len(choose)*2:].reshape(pilot.shape)
    sequences=[]
    for q,p in unique:
        excerpts=[]
        review=queries[q]
        bounds=np.flatnonzero(review==eos)
        lo=0
        for hi in bounds:
            excerpts.extend(review[lo:min(lo+14,hi)].tolist()+ids("\n"))
            lo=hi+1
        if len(bounds)!=5: raise ValueError("Expected five local review excerpts")
        sequences.append(prefix+excerpts+label+title[p,title[p]>=0].tolist()+question)
    length=max(map(len,sequences))
    print("Loading verified 30B quantization on",torch.cuda.get_device_name(0),flush=True)
    model=AutoModelForCausalLM.from_pretrained(ROOT/"base",local_files_only=True,torch_dtype=torch.bfloat16,
                    device_map={"":"cuda:0"},attn_implementation="sdpa").eval().requires_grad_(False)
    print("Loaded 30B, GPU MiB",round(torch.cuda.memory_allocated()/2**20),flush=True)
    layers=model.model.layers
    if len(layers)!=48: raise ValueError("Unexpected 30B decoder depth")
    last=layers[-1]
    projection=model.lm_head.weight[yes[0]].float()-model.lm_head.weight[no[0]].float()
    hidden_bank=torch.empty((len(unique),length,model.config.hidden_size),dtype=torch.bfloat16)
    lengths=torch.tensor([len(s) for s in sequences])
    captured=[]
    def capture(module,args,kwargs):
        captured.append((args[0] if args else kwargs["hidden_states"]).detach().cpu())
        raise PrefixDone()
    handle=last.register_forward_pre_hook(capture,with_kwargs=True)
    with torch.no_grad():
        for lo in range(0,len(unique),24):
            block=sequences[lo:lo+24]
            tokens=torch.zeros((len(block),length),dtype=torch.long,device="cuda")
            for i,s in enumerate(block): tokens[i,:len(s)]=torch.tensor(s,device="cuda")
            mask=torch.arange(length,device="cuda")[None,:]<lengths[lo:lo+len(block)].cuda()[:,None]
            try: model.model(input_ids=tokens,attention_mask=mask,use_cache=False)
            except PrefixDone: pass
            hidden_bank[lo:lo+len(block)]=captured.pop()
            if lo%120==0: print("Encoded 30B pairs",lo+len(block),"/",len(unique),flush=True)
    handle.remove()
    layer=last.self_attn
    layer.q_proj=LowRank(layer.q_proj)
    layer.v_proj=LowRank(layer.v_proj)
    positions=torch.arange(length,device="cuda")
    causal=torch.tril(torch.ones((length,length),device="cuda",dtype=torch.bool))
    def score(indices):
        h=hidden_bank[indices].cuda()
        lens=lengths[indices].cuda()
        valid=causal[None,:,:] & (positions[None,None,:]<lens[:,None,None])
        bias=torch.zeros_like(valid,dtype=h.dtype).masked_fill_(~valid,torch.finfo(h.dtype).min)
        rot=model.model.rotary_emb(h,positions[None,:])
        y=last(h,attention_mask=bias[:,None],position_ids=positions[None,:],position_embeddings=rot,
               use_cache=False,cache_position=positions)
        if isinstance(y,tuple): y=y[0]
        out=model.model.norm(y[torch.arange(len(indices),device="cuda"),lens-1]).float()
        return out@projection
    def predict():
        all_ids,back=np.unique(eval_rows,return_inverse=True)
        with torch.no_grad():
            predictions=np.concatenate([score(i).cpu().numpy() for i in np.array_split(all_ids,(len(all_ids)+15)//16)])
        return predictions[back].reshape(eval_rows.shape)
    frozen=predict()
    params=[p for p in last.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0003)
    for epoch in range(2):
        for batch in np.array_split(rng.permutation(len(train_rows)),40):
            raw=score(train_rows[batch].ravel()).view(-1,2)
            loss=F.softplus(raw[:,1]-raw[:,0]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.)
            opt.step()
        print("epoch",epoch+1,"complete",flush=True)
    tuned=predict()
    if not np.isfinite(tuned).all() or np.array_equal(tuned,frozen):
        raise ValueError("30B core produced invalid or unchanged scores")
    torch.save({k:v.cpu() for k,v in last.state_dict().items() if ".up." in k or ".down." in k},"core_lora.pt")
    with open("pilot.tmp","wb") as stream:
        np.savez_compressed(stream,sample=sample,pairs=pilot,frozen=frozen,tuned=tuned,
            revision=(ROOT/"revision.txt").read_text().strip(),seconds=time.perf_counter()-start,
            gpu_mib=torch.cuda.max_memory_allocated()/2**20,trainable=sum(x.numel() for x in params))
    Path("pilot.tmp").replace("pilot.npz")


if __name__=="__main__":
    run()

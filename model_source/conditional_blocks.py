"""v251. Learn when novel suffix spans explain product choice after a frozen OOF ranker."""
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sparse_memory_encode import load_tokens
from splade_full_mining import split
from cold_capacity import OUT as CAP,VIEWS

OUT=Path("outputs/v251_conditional_blocks")
BASE=OUT.parent/"v231_three_evidence"


@torch.no_grad()
def encode(reviews,docs,weight,rows,items):
    # Query-local dictionary over five disjoint reviews. No supervised statistics.
    q=reviews[rows]
    lookup=torch.zeros(len(q),5,len(weight),device="cuda")
    lookup.scatter_(2,q,1.)
    # Identify novel content for each candidate, excluding every token in its prefix.
    ix=items.clamp_min(0)
    doc=docs[ix]
    b,k,_=doc.shape
    local=doc[:,:,82:]
    pos=torch.arange(b,device="cuda")[:,None,None]
    # Membership by sorted prefix, without allocating a 30k dictionary per candidate.
    pre=doc[:,:,:82].sort(2).values.contiguous()
    j=torch.searchsorted(pre,local.contiguous()).clamp_max(81)
    fresh=pre.gather(2,j)!=local
    w=weight[local]*fresh
    active=lookup.transpose(1,2)[pos,local]*w[...,None]
    # Trace review coverage every 8 positions, keeping localization and cross-review support.
    a=F.pad(active,(0,0,0,2)).view(b,k,54,8,5)
    # Sort the review channels per window to remove slot identity.
    strength=a.sum(3).sort(3,descending=True).values
    overlap=a.sum(4).amax(3)
    repeat=(a[:,:,:,:-1]*a[:,:,:,1:]).sum((3,4))
    return torch.cat([strength,overlap[...,None],repeat[...,None]],3).half().cpu().numpy()


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(7,12,3,padding=1,bias=False),nn.SiLU(),
                                nn.Conv1d(12,8,3,padding=1,bias=False),nn.SiLU())
        self.readout=nn.Linear(16,1,bias=False)

    def forward(self,x):
        # A product with zero new matches gets exactly zero correction.
        b,k=x.shape[:2]
        h=self.conv(x.reshape(-1,54,7).float().transpose(1,2))
        return self.readout(torch.cat([h.amax(2),h.sum(2)/4],1)).view(b,k)


def cached():
    OUT.mkdir(exist_ok=True)
    ids,train,fold=split()
    source=np.load(BASE/"scores.npz")
    assert np.array_equal(source["fold"],fold)
    slate=np.load(BASE/"items.npz")["items"]
    path=OUT/"blind.npy"
    if not path.exists() or not (OUT/"encoded.npz").exists():
        t=time.perf_counter()
        key,r,d,_,sp=load_tokens()
        docs=np.load("outputs/v192_catalog_passage/catalog.npz")["tokens"]
        assert np.array_equal(ids,key) and np.array_equal(d,docs[:,:82])
        df=np.bincount(np.concatenate([np.unique(x) for x in docs]),minlength=30522)
        w=np.log(50001/(1.+df))
        w[df>5000]=0.
        w[sp]=0.
        q,doc=[torch.as_tensor(x.astype(np.int64),device="cuda") for x in (r,docs)]
        weight=torch.tensor(w/5,dtype=torch.float32,device="cuda")
        def cache(name,items,start):
            x=np.lib.format.open_memmap(OUT/name,"w+",dtype=np.float16,shape=(*items.shape,54,7))
            for i in range(0,len(items),96):
                sl=slice(i,i+96)
                idx=torch.as_tensor(items[sl],device="cuda",dtype=torch.long)
                x[sl]=encode(q,doc,weight,slice(start+i,start+i+96),idx)
            x.flush()
        cache("blind.npy",slate,0)
        for v in VIEWS:
            cache(v+".npy",np.load(CAP/(v+".npz"))["items"],16000)
        np.savez(OUT/"encoded.npz",seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20)
    return ids,train,source,slate


def main():
    torch.set_num_threads(3)
    torch.manual_seed(251)
    ids,train,z,slate=cached()
    x=np.load(OUT/"blind.npy",mmap_mode="r")
    target=slate[train]==ids[train,None]
    assert not np.intersect1d(ids[train],ids[15200:]).size and (target.sum(1)<=1).all()
    use=np.flatnonzero(target.any(1))
    y=torch.as_tensor(target.argmax(1),device="cuda")
    score=torch.as_tensor(z["oof"][:,:64],device="cuda")
    net=Evidence().cuda()
    def block(value):
        return torch.from_numpy(np.array(value,copy=True)).cuda()
    path=OUT/"span.pt"
    if not path.exists():
        t=time.perf_counter()
        opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.05)
        rng=np.random.default_rng(251)
        for epoch in range(5):
            ix=rng.permutation(use)
            for first in range(0,len(ix),96):
                s=ix[first:first+96]
                delta=net(block(x[train[s]]))
                loss=F.cross_entropy(score[s]+delta,y[s])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        torch.cuda.synchronize()
        torch.save(dict(seconds=time.perf_counter()-t,n=len(use),state=net.state_dict()),path)
    saved=torch.load(path,map_location="cuda",weights_only=True)
    net.load_state_dict(saved["state"])
    net.eval()
    t=time.perf_counter()
    with torch.no_grad():
        def infer(vals):
            return np.vstack([net(block(vals[i:i+128])).cpu().numpy() for i in range(0,len(vals),128)])
        output={"blind":infer(x[15200:])}
        for v in VIEWS:
            output[v]=infer(np.load(OUT/(v+".npy"),mmap_mode="r"))
    np.savez(OUT/"neural.npz",**output,seconds=time.perf_counter()-t,train=saved["seconds"],fit=saved["n"],
             peak=torch.cuda.max_memory_allocated()/2**20)
    print("conditional train",saved["n"],round(saved["seconds"],1),flush=True)


if __name__=="__main__":
    main()

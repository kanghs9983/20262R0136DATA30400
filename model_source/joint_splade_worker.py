"""Listwise text model with a no-match class and a separate keep-versus-admit loss."""
import argparse
from pathlib import Path
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED=304224
K=16


class JointEvidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.term=nn.Sequential(nn.Linear(6,12),nn.SiLU(),nn.Linear(12,8))
        self.review=nn.Sequential(nn.Linear(20,24),nn.SiLU(),nn.Linear(24,16))
        self.focus=nn.Linear(16,1)
        self.item=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,32))
        self.norm=nn.LayerNorm(32)
        self.attention=nn.MultiheadAttention(32,4,batch_first=True)
        self.score=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Dropout(.1),nn.Linear(32,1))
        self.absent=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self,terms,summary):
        weight=terms[...,1:2]
        hidden=self.term(terms)*weight
        votes=self.review(torch.cat((hidden.sum(3),hidden.amax(3),summary),3))
        focus=self.focus(votes).softmax(2)
        rep=self.item(torch.cat((votes.mean(2),votes.amax(2),(votes*focus).sum(2)),2))
        # No position embeddings, product IDs, or retrieval ranks.
        context=self.norm(rep)
        attended=self.attention(context,context,context,need_weights=False)[0]
        product=self.score(torch.cat((rep,attended),2)).squeeze(-1)
        none=self.absent(torch.cat((rep.mean(1),rep.amax(1)),1))
        return torch.cat((product,none),1)


def actions(logits):
    # One keep action covers all 10 incumbents and the explicit none-of-list class.
    keep=torch.logsumexp(torch.cat((logits[:,:10],logits[:,K:]),1),1,keepdim=True)
    return torch.cat((keep,logits[:,10:K]),1)


def objective(values,y):
    targets=torch.where((y>=10)&(y<K),y-9,0)
    return F.cross_entropy(values,y)+.5*F.cross_entropy(actions(values),targets)


def exchange_objective(values,y):
    # Condition on a label in the replaceable tail or the proposed additions.
    # The ordinary objective still calibrates the no-match option on all rows.
    mask=(y>=5)&(y<K)
    local=F.cross_entropy(values[mask,5:K],y[mask]-5,reduction="sum")
    return objective(values,y)+local/mask.sum().clamp_min(1)


def run(root,device,artifact="joint224"):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    with np.load(root/"labels.npz") as labels:
        y=torch.tensor(labels["labels"],device=device,dtype=torch.long)
        partition=labels["partition"]
    chunks=sorted(root.glob("token_*.npz"))
    assert len(chunks)==12
    def stack(name):
        blocks=[]
        for f in chunks:
            with np.load(f) as data:
                blocks.append(data[name])
        return torch.from_numpy(np.concatenate(blocks)).to(device)
    terms,stats=stack("token"),stack("summary")
    assert len(terms)==len(stats)==len(y)+8800
    train=np.flatnonzero(partition==0)
    check=np.flatnonzero(partition==1)
    assert len(check)==1200 and not np.intersect1d(train,check).size
    model=JointEvidence().to(device)
    exchange=artifact=="joint228"
    if exchange:
        parent=torch.load(root/"joint227.pt",map_location=device,weights_only=True)
        model.load_state_dict(parent["model"])
    opt=torch.optim.AdamW(model.parameters(),lr=.0006 if exchange else .002,weight_decay=.02)
    batch=128 if device=="cpu" else 384
    def apply(idx):
        return model(terms[idx].float(),stats[idx].float())
    start=time.perf_counter()
    history=[]
    path=root/(artifact+".pt")
    if path.exists():
        raise FileExistsError("Use existing result, no refitting")
    for epoch in range(4 if exchange else 10):
        model.train()
        losses=[]
        for part in np.array_split(rng.permutation(train),int(np.ceil(len(train)/batch))):
            idx=torch.tensor(part,device=device)
            opt.zero_grad(set_to_none=True)
            loss=(exchange_objective if exchange else objective)(apply(idx),y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            losses.append(loss.detach())
        model.eval()
        with torch.inference_mode():
            idx=torch.tensor(check,device=device)
            logits=torch.cat([apply(s) for s in idx.split(batch)])
            target=y[idx]
            item=logits[:,:K].argmax(1)
            row=dict(epoch=epoch+1,train=float(torch.stack(losses).mean()),
                     loss=float(objective(logits,target)),first=int((item==target).sum()),
                     absent_correct=int(((logits.argmax(1)==K)&(target==K)).sum()))
            assert np.isfinite(row["loss"])
            print(epoch+1,round(row["train"],4),round(row["loss"],4),row["first"],flush=True)
            history.append(row)
    seconds=time.perf_counter()-start
    torch.save(dict(model=model.state_dict(),epochs=len(history),seed=SEED),path)
    start=time.perf_counter()
    with torch.inference_mode():
        idx=torch.arange(len(y),len(terms),device=device)
        scores=torch.cat([apply(s) for s in idx.split(batch)])
        assert torch.isfinite(scores).all()
        # Verify that candidate order cannot determine the winning product.
        trial=idx[:32]
        order=torch.randperm(K,device=device)
        shuffled=model(terms[trial][:,order].float(),stats[trial][:,order].float())
        err=float((shuffled[:,:K]-scores[:32,order]).abs().max())
        assert err<.001
        np.savez_compressed(root/(artifact+".npz"),scores=scores.cpu().numpy(),check=logits.cpu().numpy())
    record=dict(train_seconds=seconds,inference_seconds=time.perf_counter()-start,fit=len(train),
                validation=len(check),epochs=history,permutation_error=err,device=device,
                gpu_mib=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None)
    if exchange:
        record.update(parent="joint227",actionable_train=int(((y[train]>=5)&(y[train]<K)).sum()))
    (root/(artifact+".json")).write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("outputs/v224_listwise"))
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--artifact",choices=["joint224","joint227","joint228"],default="joint224")
    args=parser.parse_args()
    run(args.root,args.device,args.artifact)

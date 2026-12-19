"""T4 worker. No network calls. No example identifiers or item features."""
from itertools import combinations
from pathlib import Path
import time,hashlib
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

PAIRS=list(combinations(range(5),2))
EPOCHS=14

class SplitNet(nn.Module):
    """Equivariant logits for every hidden 2+3 cut and an intact set."""
    def __init__(self):
        super().__init__()
        adjacent=torch.tensor([[len(set(i)&set(j))==1 for j in PAIRS] for i in PAIRS]).float()
        self.register_buffer('touch',adjacent/6,persistent=False)
        self.register_buffer('far',(1-adjacent-torch.eye(10))/3,persistent=False)
        self.input=nn.Sequential(nn.Linear(15,64),nn.SiLU(),nn.Linear(64,64))
        self.updates=nn.ModuleList([nn.Sequential(nn.LayerNorm(192),nn.Linear(192,96),
            nn.SiLU(),nn.Linear(96,64)) for i in range(2)])
        self.head=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,64),nn.SiLU(),nn.Linear(64,1))
    def gather(self,x):
        # One within-pair edge, six cross-pair edges, three within-triple edges.
        return torch.cat([x,self.touch@x,self.far@x],dim=-1)
    def forward(self,x):
        h=self.input(x)
        for fn in self.updates:h=h+fn(self.gather(h))
        cuts=self.head(self.gather(h)).squeeze(-1)
        return F.pad(cuts,(1,0),value=0.)

def train():
    path=Path('/content/relations.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='6fba220cca3a3454f8d79cdc891dd13b071050937c207012f2787bfea6d4b596'
    z=np.load(path,allow_pickle=False)
    assert set(z.files)=={'edges','different','block'}
    x=torch.tensor(z['edges'],device='cuda').float()/255.
    y=torch.tensor(z['different'],device='cuda').long()
    groups=torch.tensor(z['block'],device='cuda')
    print('GPU',torch.cuda.get_device_name(0),'examples',len(x),flush=True)
    out={}
    for j in range(4):
        torch.manual_seed(304632+j)
        take=torch.where(groups!=j)[0]
        assert not (groups[take]==j).any()
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        mean=x[take].mean((0,1));scale=x[take].std((0,1)).clamp_min(.01)
        h=(x-mean)/scale
        model=SplitNet().cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=.00012)
        # Edges are canonicalized so the real 2-vs-3 split, when it exists,
        # is cut 1. No edge has a position embedding, bias or free parameters.
        for e in range(EPOCHS):
            total=0.
            model.train()
            for idx in take[torch.randperm(len(take),device='cuda')].split(768):
                opt.zero_grad(set_to_none=True)
                pred=model(h[idx])
                loss=F.cross_entropy(pred,y[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                total+=loss.detach()*len(idx)
            schedule.step()
            if e in (0,EPOCHS-1):
                print('omitted',j,'epoch',e+1,'train nll',round(float(total)/len(take),5),flush=True)
        model.eval()
        with torch.no_grad():
            # Held graph loss is diagnostic only. No model selection.
            test=torch.where(groups==j)[0]
            pred=torch.cat([model(h[b]) for b in test.split(512)])
            nll=F.cross_entropy(pred,y[test])
            assert torch.isfinite(nll)
            correct=(pred[:,1:].argmax(1)==0)[y[test]==1].float().mean()
            print('omitted',j,'nll',round(nll.item(),4),'cut accuracy',round(correct.item(),4),flush=True)
            stats=np.array([len(take),len(test),nll.item(),correct.item(),time.monotonic()-start,
                            torch.cuda.max_memory_allocated()/2**20])
        out[f'stats{j}']=stats
        out[f'mean{j}']=mean.cpu().numpy()
        out[f'scale{j}']=scale.cpu().numpy()
        for key,value in model.state_dict().items():out[f'm{j}_{key}']=value.cpu().numpy()
    dst=Path('/content/splitnet632.npz')
    np.savez(dst,**out)
    print('result sha256',hashlib.sha256(dst.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':train()

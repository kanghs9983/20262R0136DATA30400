"""T4 training on anonymous relation graphs. Reuse the exact same natural
positive and rival slates in the two stages, freeze the matched control.
"""
from pathlib import Path
import numpy as np,torch,time,hashlib
from torch import nn
from torch.nn import functional as F
SHA=["2e3ba06374ed0e2355b5f8ed85dd7f3f5f5d7c9e2978359af172945ea474b37b","fc0a31f93b58610b368361ae65a56a5c75ac2e08fd41ff532967b8e4f87876cc","02c43d33e03c8dd2657a1109ea05023977779621f41ee661314575e7a8c6f3f0","a359c899a0c1d9167d2298248124fb6d8ace359865bc980841d70f8321e63f94"]

class Duel(nn.Module):
    def __init__(self):
        super().__init__()
        def net(d,k):
            return nn.Sequential(nn.Linear(d,32),nn.SiLU(),nn.Linear(32,k))
        self.term=net(8,12)
        self.base=net(5+24,1)
        self.enc=net(10,12)
        self.delta=net(5+12*6,1)
    def control(self,m,x):
        token=m[:,:,:5,:8]
        t=self.term(token)*(token[:,:,:,0:1]>0)
        return self.base(torch.cat([x,t.sum(2),t.amax(2)],-1)).squeeze(-1)
    def challenge(self,m,x,edge):
        h=self.enc(m)*(m[:,:,:,0:1]>0)
        a,b=h[:,:,:5],h[:,:,5:]
        local=torch.cat([a.sum(2),b.sum(2)],2)
        avg=edge@local/edge.sum(2,keepdim=True).clamp_min(1.)
        r=self.delta(torch.cat([x,local,a.amax(2),b.amax(2),local-avg],2)).squeeze(-1)
        return r-r.mean(1,keepdim=True)

def criterion(s,y,adj):
    # Only within training: place extra weight on confusing near alternatives.
    i=torch.arange(len(s),device=s.device)
    opponents=adj[i,y]+adj[i,:,y]
    pair=F.softplus(s-s[i,y,None])
    return F.cross_entropy(s,y)+.8*((pair*opponents).sum(1)/opponents.sum(1).clamp_min(1)).mean()

def run():
    t=time.monotonic()
    sets=[]
    for j,digest in enumerate(SHA):
        path=Path(f'/content/duel{j}.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        a=np.load(path,allow_pickle=False)
        assert set(a.files)=={'measure','base','adjacent','choice'}
        sets.append(a)
    def load(k):
        a=np.concatenate([q[k] for q in sets])
        if k=='adjacent':a=np.unpackbits(a,axis=-1)
        return torch.as_tensor(a,device='cuda')
    torch.manual_seed(304639)
    torch.cuda.reset_peak_memory_stats()
    m=load('measure').float()/255
    x=load('base').float()/32
    edge=load('adjacent').float()
    y=load('choice').long()
    assert x.shape==(13125,48,5) and edge.shape==x.shape[:2]+(48,)
    assert not edge.diagonal(dim1=1,dim2=2).any()
    model=Duel().cuda()
    fixed=None
    stats=[]
    for stage,epochs in enumerate((12,12)):
        if stage:
            model.base.requires_grad_(False)
            model.term.requires_grad_(False)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.003,weight_decay=.02)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00025)
        for e in range(epochs):
            total=0.
            for i in torch.randperm(len(y),device='cuda').split(192):
                opt.zero_grad(set_to_none=True)
                if stage:
                    r=model.challenge(m[i],x[i],edge[i])
                    loss=criterion(fixed[i]+r,y[i],edge[i])+.01*r.square().mean()
                else:
                    loss=criterion(model.control(m[i],x[i]),y[i],edge[i])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
                total+=loss.detach()*len(i)
            scheduler.step()
            if e in [0,epochs-1]:
                print('stage',stage,'epoch',e+1,'objective',round(float(total)/len(y),5),flush=True)
        with torch.no_grad():
            if stage==0:fixed=torch.cat([model.control(m[i:i+192],x[i:i+192]) for i in range(0,len(y),192)])
            assert torch.isfinite(total)
            stats.append([float(total)/len(y),time.monotonic()-t,torch.cuda.max_memory_allocated()/2**20])
    f=Path('/content/duel639.npz')
    np.savez(f,stats=stats,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    print('weights digest',hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':run()

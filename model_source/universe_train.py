"""Train all-product likelihood and its conditional-on-shortlist counterfactual.
All optimizer state and all labels stay local. Same modules, epochs and batches."""
from pathlib import Path
import time,sys,os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from universe_cache import (C,D,G,BLOCK,W,groups,files,manifest,check,sha,commit,pace,
                           GALLERY,design,threadpool_limits)

SEED=3041218
EPOCHS=6
BATCH=8
ARMS=['conditional','all']
def weight(t):return D/(t+'.pt')
def src():return [sha(manifest('donor')),sha(GALLERY/'gallery.npz'),sha(Path(__file__))]

class Purchase(nn.Module):
    """A latent buyer may be silent, identify a unique variant, or support
    multiple plausible items. Learn the common and strongest evidence."""
    def __init__(self):
        super().__init__()
        self.explain=nn.Sequential(nn.Linear(4,8),nn.SiLU(),nn.Linear(8,8),nn.Softplus())
        self.decide=nn.Sequential(nn.Linear(22,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1,bias=False))
        self.direct=nn.Linear(6,1,bias=False)
    def forward(self,x):
        common=x[...,:6]
        e=self.explain(x[...,6:].reshape(*x.shape[:2],5,4))
        pool=torch.cat((common,e.mean(2),e.max(2).values),2)
        return (self.direct(common)+self.decide(pool)).squeeze(-1)

def load_net(t,srcs):
    data=torch.load(weight(t),map_location='cpu',weights_only=True)
    assert data['arm']==t and data['source']==srcs and data['epoch']==EPOCHS
    assert data['train']==groups()['donor'].tolist()
    net=Purchase()
    net.load_state_dict(data['net'])
    return net.eval().cuda(),data

def train(t,info,srcs):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    g,f,tr,b,h=design()
    q=info['q']
    assert np.array_equal(q,np.flatnonzero(f==0)) and not np.isin(g[q],g[tr]).any()
    cand=np.load(GALLERY/'gallery.npz')['p'][q]
    ok=(cand==g[q,None]).any(1)
    target=(cand==g[q,None]).argmax(1)
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    net=Purchase().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03,fused=True)
    paths=files('donor')
    limited=t=='conditional'
    if limited:
        cached=np.empty((*cand.shape,W),'f2')
        for i,path in enumerate(paths):
            ix=slice(i*BLOCK,(i+1)*BLOCK)
            cached[ix]=np.load(path,mmap_mode='r')[np.arange(BLOCK)[:,None],cand[ix]]
    hist=[]
    tmp=D/(t+'.partial')
    prior_time=prior_peak=0.
    if tmp.exists():
        state=torch.load(tmp,map_location='cpu',weights_only=True)
        assert state['arm']==t and state['source']==srcs and state['train']==q.tolist()
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['optimizer'])
        rng.bit_generator.state=state['random']
        hist=state['history']
        assert len(hist)==state['epoch']
        prior_time=state['fit']
        prior_peak=state['peak']
    for epoch in range(len(hist),EPOCHS):
        ll=torch.zeros((),device='cuda')
        hit=torch.zeros((),device='cuda')
        n=0
        for j,i in enumerate(rng.permutation(len(paths))):
            ix=np.arange(i*BLOCK,(i+1)*BLOCK)
            data=cached[ix] if limited else np.load(paths[i],allow_pickle=False)
            for offsets in np.split(rng.permutation(len(ix)),BLOCK//BATCH):
                if limited:offsets=offsets[ok[ix[offsets]]]
                if not len(offsets):continue
                rows=ix[offsets]
                y=torch.as_tensor(target[rows] if limited else g[q[rows]],dtype=torch.long,device='cuda')
                x=torch.from_numpy(data[offsets]).cuda().float()
                opt.zero_grad(set_to_none=True)
                z=net(x)
                assert z.shape==(len(rows),300 if limited else G)
                loss=F.cross_entropy(z,y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    ll+=loss.detach()*len(y)
                    hit+=(z.topk(10,dim=1).indices==y[:,None]).sum()
                    n+=len(rows)
                del z,x,loss
            if j%12==0:pace()
        assert n==(int(ok.sum()) if limited else len(q))
        hist.append([float(ll/n),int(hit)])
        if epoch==EPOCHS-3:
            for group in opt.param_groups:group['lr']*=.35
        print(t,epoch,n,round(hist[-1][0],4),int(hit),'elapsed',round(time.perf_counter()-start,2),flush=True)
        # Only an interrupted run may use this local optimizer checkpoint.
        stage=tmp.with_suffix('.stage')
        torch.save(dict(net=net.state_dict(),arm=t,epoch=epoch+1,source=srcs,train=q.tolist(),history=hist,
                       fit=prior_time+time.perf_counter()-start,peak=max(prior_peak,torch.cuda.max_memory_allocated()/2**20),
                       commit=commit(),optimizer=opt.state_dict(),random=rng.bit_generator.state),stage)
        stage.replace(tmp)
    tmp.rename(weight(t))
    torch.cuda.empty_cache()

def main():
    verify='--verify' in sys.argv
    torch.backends.cuda.matmul.allow_tf32=True
    info=check('donor',full=True)
    srcs=src()
    assert len(info['q'])%BLOCK==0
    for t in ARMS:
        if not weight(t).exists():
            assert not verify
            train(t,info,srcs)
        _,data=load_net(t,srcs)
        print(t,'checked',len(data['train']),data['peak'],flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):main()

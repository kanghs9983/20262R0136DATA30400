"""Learn how the omitted buyer distinguishes the nearest four-buyer rival.
No extra training labels and the intervened critic is never inherited."""
import time,sys
import torch
from torch import nn
import numpy as np
from arbiter_packet import MAP,SEND,RETURN,source as rank_source
from arbiter_t4 import rival
from frontier_edges import EDGE,FILE,CACHE,ADDED,EXTRA,inputs,key
from revelation_fit import (material,Judge,learn,ROOT,LOCAL,INDEX,sha,commit,save,design,
                           threadpool_limits,source as panel_source,model as prev,result as prior)

SCOPE=ROOT/'arbiter'
SCOPE.mkdir(exist_ok=True)
PAIR=SCOPE/'material.npz'
ARMS=['per_buyer','misaligned','excluded']
def model(a):return prev(a) if a=='ordinary' else SCOPE/f'{a}.pt'
def result(a):return prior(a) if a=='ordinary' else SCOPE/f'{a}.npz'
def source():return [*panel_source(),sha(EDGE),sha(MAP),sha(SEND),sha(RETURN)]
def prepared(verify):
    if PAIR.exists():
        a=np.load(PAIR)
        assert a['proof'].tolist()==source()
        if not verify:return
    else:assert not verify
    t=time.perf_counter()
    a=np.load(MAP)
    z=np.load(RETURN)
    assert z['digest']==a['packet']==sha(SEND) and a['source'].tolist()==rank_source()
    anon=np.load(SEND)
    raw=z['opponent']
    ix=np.linspace(0,len(raw)-1,12,dtype=int)
    torch.set_num_threads(2)
    cpu=rival(torch.from_numpy(anon[ix])).numpy()
    assert np.array_equal(raw[ix],cpu)
    # Anonymous order -> physical rival for the relevant buyer in the original panel.
    item=a['item']
    row=np.arange(len(raw))[:,None,None]
    take=raw[a['reverse']]
    rivals=item[row,take]
    rivals=np.take_along_axis(rivals,item.argsort(1)[:,:,None],1)
    rivals=np.take_along_axis(rivals,a['voter'][:,None,:],2)
    w=int(a['width'])
    rivals=np.concatenate([rivals,rivals[-w:]])
    layout=np.load(LOCAL)
    pos=layout['live']
    idx=np.arange(len(pos))[:,None,None]
    assert pos[idx,rivals][pos].all()
    assert not ((np.arange(600)[None,:,None]==rivals)&pos[:,:,None]).any()
    rivals[~pos]=0
    gallery=np.load(INDEX)
    products=gallery['p']
    assert np.load(EDGE)['proof'].tolist()==inputs()
    kk=key(gallery['q'],products)
    remaining=gallery['ok'].copy()
    x=np.zeros((*kk.shape,5,8),'f2')
    for f in (FILE,EXTRA,ADDED,CACHE,EDGE):
        z=np.load(f)
        keys=z['keys']
        order=keys.argsort()
        r,c=np.where(remaining)
        ids=kk[r,c]
        k=order[np.searchsorted(keys[order],ids).clip(max=len(keys)-1)]
        yes=keys[k]==ids
        ii,jj=r[yes],c[yes]
        x[ii,jj]=z['x'][k[yes]]
        remaining[ii,jj]=False
    assert not remaining.any() and np.isfinite(x).all()
    values=dict(opponent=rivals,x=x,proof=source())
    if PAIR.exists():
        a=np.load(PAIR)
        for k,t in values.items():np.testing.assert_array_equal(t,a[k])
    else:save(PAIR,**values,seconds=time.perf_counter()-t,commit=commit())
    print('paired offers verified',int(pos.sum()),flush=True)

def dataset():
    z,y,mu,sd=material()
    a=np.load(PAIR)
    x=a['x']
    seq=z[1][:len(y)].cpu().numpy()
    live=z[2][:len(y)].cpu().numpy()
    total=ss=count=0.
    for j in range(0,len(y),128):
        sl=slice(j,j+128)
        c=x[seq[sl]][live[sl]].astype('d').reshape(-1,8)
        total+=c.sum(0);ss+=np.einsum('ij,ij->j',c,c);count+=len(c)
    center=total/count
    std=np.sqrt((ss/count-center**2).clip(1.e-6))
    ids=torch.from_numpy(a['opponent'].astype('i')).cuda()
    d=torch.as_tensor(x,device='cuda')
    return (*z,d,ids),y,np.r_[mu,center],np.r_[sd,std]

class Joint(nn.Module):
    def __init__(self,mu,sd):
        super().__init__()
        self.register_buffer('mu',torch.as_tensor(mu,dtype=torch.float32))
        self.register_buffer('sd',torch.as_tensor(sd,dtype=torch.float32))
        self.base=Judge(mu[:-8],sd[:-8])
        self.review=nn.Sequential(nn.Linear(16,20),nn.SiLU(),nn.Linear(20,10),nn.SiLU())
        self.assess=nn.Sequential(nn.Linear(31,24),nn.SiLU(),nn.Linear(24,8),nn.SiLU())
        self.proof=nn.Linear(16,1,bias=False)
        nn.init.zeros_(self.proof.weight)
    def forward(self,data,i,arm):
        common=data[:6]
        s=self.base(common,i,'ordinary')
        seq,ok=common[1][i],common[2][i]
        x=data[6][seq].float()
        mu=self.mu[-8:]
        centered=((x-mu)/self.sd[-8:]).clamp(-6.,6.)
        b=common[4][i,:,1].masked_fill(~ok,-1.e5)
        center=(b.softmax(1)[:,:,None,None]*centered).sum(1,keepdim=True)
        h=self.review(torch.cat([centered,centered-center],3))
        ix=data[7][i].long()
        if arm=='misaligned':ix=ix.roll(2,dims=-1)
        if arm=='per_buyer':
            other=h
            gap=torch.zeros_like(ix,dtype=h.dtype)
        else:
            row=torch.arange(len(i),device=i.device)[:,None,None]
            u=torch.arange(5,device=i.device)[None,None,:]
            other=h[row,ix,u]
            gap=(b[:,:,None]-b[row,ix]).clamp(-9.,9.)/3.
        verdict=self.assess(torch.cat([h,other,h-other,gap[:,:,:,None]],3))
        change=self.proof(torch.cat([verdict.mean(2),verdict.amax(2)],2)).squeeze(-1)
        return s+change.masked_fill(~ok,0.)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        verify='--verify' in sys.argv
        prepared(verify)
        data=dataset()
        for tag in ARMS:
            learn(data,tag,verify,factory=Joint,receipt=source,model=model,result=result,ordinary=True)

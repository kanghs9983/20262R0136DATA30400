"""One likelihood over all live products. Jointly train a reviewer and an
exactly supported competition branch. Old graph parameters are never inputs."""
import sys
import numpy as np
import torch
from torch import nn
from repeat_buyer import source,pool,load,Joint,learn,checkpoint,scores,TAG,threadpool_limits
from court_panel import D,file,proof,sha
from slate_gnn import Comparison,features

ARMS=['isolated','market_graph']
def model(i,t):return checkpoint(i,t) if t==TAG else D/f'{t}{i}.pt'
def output(i,t):return scores(i,t) if t==TAG else D/f'{t}{i}.npz'
def receipt(i):return [*source(i),sha(file(i))]

def inputs(i,universe):
    z,y,mu,sd=load(i,universe)
    raw=np.load(file(i))
    assert raw['proof'].tolist()==proof(i) and float(raw['error'])<.0001
    pos,s,active,edge,ix,valid,attr=(torch.from_numpy(raw[k]).cuda() for k in
        ('pos','s','active','edge','ix','valid','attr'))
    assert active.sum()==z[3].sum() and z[3].gather(1,pos.long())[active].all()
    assert not valid[~active].any() and ix.shape[-1]==4
    # Same natural training support as the conditional judge. Moments are
    # measured again instead of importing any fitted representation.
    use=(y>=0)&z[3][:len(y)].gather(1,y.clamp_min(0)[:,None]).flatten()
    m=v=n=0.
    for ids in torch.where(use)[0].split(96):
        a=features(edge[ids],s[ids],active[ids])[active[ids]].reshape(-1,18)
        m=m+a.sum(0,dtype=torch.float64)
        v=v+a.square().sum(0,dtype=torch.float64)
        n+=len(a)
    avg=m/n
    std=((v-n*avg.square())/(n-1)).clamp_min(1.e-8).sqrt()
    print(i,'active',int(use.sum()),'device MiB',int(torch.cuda.memory_allocated()/2**20),flush=True)
    return (*z,pos,s,active,edge,ix,valid,attr),y,np.r_[mu,avg.cpu().numpy()],np.r_[sd,std.cpu().numpy()]

class Court(nn.Module):
    def __init__(self,mu,sd):
        super().__init__()
        self.register_buffer('mu',torch.as_tensor(mu,dtype=torch.float32))
        self.register_buffer('sd',torch.as_tensor(sd,dtype=torch.float32))
        self.market=Joint(mu[:-18],sd[:-18])
        self.compare=Comparison(self.mu[-18:].clone(),self.sd[-18:].clone())

    def forward(self,data,i,arm):
        score=self.market(data[:8],i,'per_buyer')
        loc,s,active,edge,ix,valid,attr=(a[i] for a in data[8:])
        x=features(edge,s,active)
        kind='mlp' if arm=='isolated' else 'graph_mlp'
        after=self.compare(s,active,x,ix.long(),valid,attr,kind)
        # Unscored and reference positions are zeros, including padding mapped to slot zero.
        return score.scatter_add(1,loc.long(),(after-s).masked_fill(~active,0.))

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        data=pool()
        for i in (range(1,4) if '--repeat' in sys.argv else [0]):
            ds=inputs(i,data)
            for arm in ARMS:
                learn(ds,arm,'--verify' in sys.argv,factory=Court,ordinary=True,receipt=lambda:receipt(i),
                      model=lambda t:model(i,t),result=lambda t:output(i,t))
            del ds
            torch.cuda.empty_cache()

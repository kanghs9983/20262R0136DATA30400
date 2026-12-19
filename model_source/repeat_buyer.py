"""Reproduce the ungated C45 buyer on exclusions 1..3, including the seed."""
import sys,time
import numpy as np
import torch
from repeat_panel import path,panel,HOME,design,commit,sha,threadpool_limits
from arbiter_fit import PAIR,source as previous,Joint,learn,INDEX,model as first,result as prior
from revelation_fit import features
from frontier_market import source as input_proof

TAG='per_buyer'
def checkpoint(i,t):return first(t) if not i and t==TAG else HOME/f'{t}{i}.pt'
def scores(i,t):return prior(t) if not i and t==TAG else HOME/f'{t}{i}.npz'
def source(i):return [sha(f) for f in (INDEX,PAIR,path(i))]

def pool():
    z=dict(np.load(INDEX))
    assert z['source'].tolist()==input_proof()
    a=np.load(PAIR)
    assert a['proof'].tolist()==previous()
    edge=a['x']
    x=features(z)
    assert x.shape[:2]==edge.shape[:2]==z['p'].shape
    assert np.array_equal(z['q'],design()[2])
    return z,x,edge

def load(i,universe):
    z,x,edge=universe
    g,_,tr,b,_=design()
    a=panel(i)
    n=(b[tr]!=i).sum()
    seq=a['seq']
    valid=a['live']
    offered=a['seen']
    # Memory nominations may displace some role-blind retrievals.
    assert not offered[:,300:].any() and not (offered&~valid).any()
    seq0,ok=seq[:n],valid[:n]
    truth=(z['p'][seq0]==g[tr[seq0],None])&ok
    assert truth.sum(1).max()==1
    y=np.where(truth.any(1),truth.argmax(1),-1)
    def moments(t,w):
        m=s=cnt=0.
        for k in range(0,n,w):
            sl=slice(k,k+w)
            v=t[seq0[sl]][ok[sl]].astype('d').reshape(-1,t.shape[-1])
            m+=v.sum(0);s+=np.einsum('ij,ij->j',v,v);cnt+=len(v)
        mu=m/cnt
        return mu,np.sqrt((s/cnt-mu**2).clip(1.e-6))
    mu,sd=map(np.concatenate,zip(moments(x,100),moments(edge,128)))
    def gpu(t):return torch.as_tensor(t,device='cuda')
    # C45 per_buyer never uses exposure weights or rival IDs.
    dummy=torch.zeros((1,1,1),device='cuda').expand(len(seq),600,4)
    rhs=torch.zeros((1,1,1),device='cuda',dtype=torch.long).expand(len(seq),600,5)
    data=gpu(x),gpu(seq.astype('i8')),gpu(valid),gpu(offered),gpu(a['bids']),dummy,gpu(edge),rhs
    print(i,'train',n,int((y>=0).sum()),flush=True)
    return data,gpu(y),mu,sd

def run(verify):
    universe=pool()
    for i in ([0,1,2,3] if verify else [1,2,3]):
        a=load(i,universe)
        learn(a,TAG,verify,factory=Joint,ordinary=True,receipt=lambda:source(i) if i else previous(),
              model=lambda t:checkpoint(i,t),result=lambda t:scores(i,t))
        del a
        torch.cuda.empty_cache()

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--verify' in sys.argv)

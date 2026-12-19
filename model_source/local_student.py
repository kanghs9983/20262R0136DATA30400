"""Train task-only impact scores with and without out-of-fold teacher supervision."""
import argparse,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import sparse as sp
from local_postings import OUT,N,DEV,matrix
from local_matches import K

class Impact(nn.Module):
    """Every posting has five impacts, one for each nonzero review support count."""
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(15,64),nn.SiLU(),nn.Linear(64,32),
                                  nn.SiLU(),nn.Linear(32,5))
        self.register_buffer('votes',torch.arange(1,6,dtype=torch.float32).sqrt())
    def forward(self,x):
        # Use lexical IDF as a positive scale, learn contextual strength from scratch.
        score=self.layers(x).clamp(-8,6)
        return F.softplus(score)*self.votes*(x[:,:1]*4.5)

def train(post,run,device,holdout=None):
    torch.manual_seed(304257)
    m=Impact().to(device)
    z=np.load(OUT/'matches.npz')
    g=np.load(OUT/'layout.npz')['gold'][:N]
    y=torch.as_tensor((z['pool']==g[:,None]).argmax(1),device=device)
    target=F.one_hot(y,K).float()
    temp=1.6
    if run=='distilled':
        soft=torch.as_tensor(np.load(OUT/'teacher.npz')['oof'],device=device)
        # Distil only when the target was retrieved and the OOF teacher ranks it well.
        rank=(soft>soft.gather(1,y[:,None])).sum(1)
        trust=torch.as_tensor(z['natural'],device=device)*torch.where(rank<10,.45,.10)
        dist=F.softmax(soft/temp,1)
    begin=time.perf_counter()
    optim=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.004)
    loc=torch.as_tensor(z['idx'],device=device)
    votes=torch.as_tensor(z['n'].astype('i')-1,device=device)
    counts=z['ct']
    event=np.repeat(np.arange(len(counts),dtype='i'),counts)
    ptr=np.r_[0,np.cumsum(counts)][::K]
    owners=torch.as_tensor(event,device=device)
    rng=np.random.default_rng(304257)
    # Fixed batches preserve contiguous postings, row order was randomized before mining.
    for epoch in range(8):
        m.train()
        losses=[]
        for a in rng.permutation(np.arange(0,N,160)):
            b=min(a+160,N)
            if holdout is not None and holdout[a]:
                assert holdout[a:b].all()
                continue
            sl=slice(ptr[a],ptr[b])
            p=m(post[loc[sl]]).gather(1,votes[sl,None].long()).flatten()
            raw=p.new_zeros((b-a)*K).scatter_add_(0,(owners[sl]-int(a*K)).long(),p).view(b-a,K)
            cost=F.cross_entropy(raw,target[a:b],reduction='none')
            if run=='distilled':
                aux=F.cross_entropy(raw/temp,dist[a:b],reduction='none')*temp**2
                cost=(1-trust[a:b])*cost+trust[a:b]*aux
            optim.zero_grad(set_to_none=True)
            loss=cost.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),2.)
            optim.step()
            losses.append(loss.detach())
        if epoch in [0,7]:
            print(run,epoch,float(torch.stack(losses).mean()),flush=True)
    if device=='cuda':torch.cuda.synchronize()
    return m,time.perf_counter()-begin

@torch.inference_mode()
def search(m,post):
    q=matrix('q')[N:]
    d=matrix('ptr')
    m.eval()
    values=np.vstack([m(rows).cpu().numpy() for rows in post.split(65536)])
    # A single exact inverted index over all 50k items, without pre-existing candidates.
    active=np.unique(q.indices)
    co=d.tocoo()
    keep=np.isin(co.col,active)
    cols=co.col[keep]
    docs=co.row[keep]
    maps=np.full(d.shape[1],-1,dtype='i')
    maps[active]=np.arange(len(active))
    left=sp.csr_matrix((np.ones(q.nnz,dtype='f'),maps[q.indices]*5+q.data.astype('i')-1,
                        q.indptr),shape=(q.shape[0],len(active)*5))
    right=sp.csr_matrix((values[keep].ravel(),(np.repeat(maps[cols]*5,5)+np.tile(
        np.arange(5,dtype='i'),len(cols)),np.repeat(docs,5))),shape=(len(active)*5,d.shape[0]))
    res=[];scores=[]
    for i in range(0,left.shape[0],96):
        s=(left[i:i+96]@right).toarray()
        k=300
        r=np.argpartition(-s,k-1,axis=1)[:,:k]
        v=np.take_along_axis(s,r,1)
        order=np.lexsort((r,-v),axis=1)
        res.append(np.take_along_axis(r,order,1).astype('i'))
        scores.append(np.take_along_axis(v,order,1))
    return np.vstack(res),np.vstack(scores)

def run(method):
    if (OUT/(method+'.npz')).exists():return
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    post=torch.from_numpy(np.load(OUT/'post.npy')).to(device)
    model,seconds=train(post,method,device)
    start=time.perf_counter()
    rank,score=search(model,post)
    assert np.isfinite(score).all() and rank.shape==(DEV+4000,300)
    peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else np.nan
    torch.save(model.state_dict(),OUT/(method+'.pt'))
    np.savez(OUT/(method+'.npz'),rank=rank,score=score,train=seconds,seconds=time.perf_counter()-start,peak=peak)
    print(method,'train',round(seconds,1),'search',round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('method',choices=['gold','distilled'])
    run(p.parse_args().method)

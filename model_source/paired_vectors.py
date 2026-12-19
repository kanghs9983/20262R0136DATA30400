"""v271. Learn a shared catalog and two-review/three-review retrieval space from scratch."""
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from local_postings import matrix,OUT,N,DEV

DEST=OUT.parent/'v271_views'
DIM=192
SEED=304271

def padded(x,importance,token,cap):
    # Only catalog vocabulary and document frequencies determine the projection.
    p=np.zeros((x.shape[0],cap),np.int32)
    weight=np.zeros(p.shape,np.float32)
    for a in range(x.shape[0]):
        l,u=x.indptr[a:a+2]
        j=x.indices[l:u]
        v=np.sqrt(x.data[l:u])*importance[j]
        ix=np.argpartition(-v,cap-1)[:cap] if len(j)>cap else np.arange(len(j))
        p[a,:len(ix)]=token[j[ix]]
        weight[a,:len(ix)]=v[ix]
    return p,weight

def prepare():
    DEST.mkdir(exist_ok=True)
    path=DEST/'input.npz'
    if path.exists():return
    t=time.perf_counter()
    z=np.load(OUT/'layout.npz')
    df=z['df']
    phrase=z['meta'][:,0]
    keep=(df>=10)&(phrase==0)
    token=np.zeros(len(df),'i')
    token[keep]=np.arange(1,1+keep.sum())
    # Preserve exact cross-field identity even for rare catalog terms.
    token[~keep]=1+keep.sum()+np.random.default_rng(SEED).integers(2**15,size=(~keep).sum())
    importance=(np.log(50001/(1+df))**.6*(1-.55*phrase)).astype('f')
    title,tw=padded(matrix('title')+.75*matrix('store'),importance,token,56)
    body,bw=padded(matrix('body'),importance,token,128)
    review,rw=padded(matrix('rev'),importance,token,64)
    # Give each review equal mass. A random subset is drawn inside the training loop.
    rw/=np.maximum(1,np.linalg.norm(rw,axis=1,keepdims=True))
    np.savez(path,title=title,tw=tw,body=body,bw=bw,review=review.reshape(-1,5,64),
             rw=rw.reshape(-1,5,64),size=int(token.max()+1),seconds=time.perf_counter()-t)
    print('built',int(token.max()+1),'terms',round(time.perf_counter()-t,1),flush=True)

class Encoder(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.table=nn.EmbeddingBag(size,DIM,mode='sum',padding_idx=0)
        nn.init.normal_(self.table.weight,std=.065)
        self.map=nn.Linear(DIM,DIM,bias=False)
        nn.init.eye_(self.map.weight)

    def words(self,x,w):
        return F.normalize(self.table(x.reshape(len(x),-1),per_sample_weights=F.dropout(
            w.reshape(len(x),-1),.13,self.training)),dim=-1)

    def document(self,data,j):
        a=self.words(data['title'][j],data['tw'][j])
        b=self.words(data['body'][j],data['bw'][j])
        return F.normalize(a+.85*b),a,b

    def query(self,data,i,slots):
        v=data['review'][i[:,None],slots]
        w=data['rw'][i[:,None],slots]
        return F.normalize(self.map(self.words(v,w)))

def objective(a,b):
    s=(a@b.T)/.055
    target=torch.arange(len(a),device=a.device)
    return (F.cross_entropy(s,target)+F.cross_entropy(s.T,target))*.5

def sync():
    if torch.cuda.is_available():torch.cuda.synchronize()

def train(data,ids,rows,base):
    torch.manual_seed(SEED)
    model=Encoder(data['size']).to(ids.device)
    if base:model.load_state_dict(torch.load(DEST/'catalog.pt',map_location=ids.device,weights_only=True))
    opt=torch.optim.AdamW(model.parameters(),lr=.003 if base else .005,fused=ids.is_cuda)
    start=time.perf_counter()
    for epoch in range(7 if base else 3):
        losses=[]
        order=rows[torch.randperm(len(rows),device=ids.device)]
        for batch in order.split(640):
            if len(batch)<2:continue
            if not base:
                _,t,b=model.document(data,batch)
                loss=objective(t,b)
            else:
                d,t,b=model.document(data,ids[batch])
                slots=torch.rand(len(batch),5,device=ids.device).argsort(1)
                a=model.query(data,batch,slots[:,:2])
                c=model.query(data,batch,slots[:,2:])
                # Tied alignment: each positive is the only matching product in this batch.
                loss=(objective(F.normalize(a+c),d)+.45*objective(a,c)
                      +.25*objective(c,t)+.15*objective(a,b))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            losses.append(loss.detach())
        if epoch in (0,2,6):
            print('paired' if base else 'catalog',epoch+1,round(float(torch.stack(losses).mean()),4),
                  round(time.perf_counter()-start,1),flush=True)
    sync()
    return model.eval(),time.perf_counter()-start

@torch.inference_mode()
def encode(model,data):
    device=model.table.weight.device
    docs=torch.cat([model.document(data,i)[0] for i in torch.arange(50000,device=device).split(512)])
    q=[]
    for i in torch.arange(data['review'].shape[0],device=device).split(512):
        q.append(torch.stack([model.query(data,i,torch.tensor(k,device=device)) for k in
                              [[0,1,2,3,4],[3,4],[0,1,2],[0,4],[1,2,3]]],1))
    return docs,torch.cat(q)

def run():
    prepare()
    torch.set_num_threads(5)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_float32_matmul_precision('high')
    data={k:torch.as_tensor(v,device=device) if k!='size' else int(v) for k,v in np.load(DEST/'input.npz').items()}
    ids=torch.as_tensor(np.load(OUT/'layout.npz')['gold'][:N],device=device)
    assert len(ids.unique())==N
    if not (DEST/'catalog.pt').exists():
        model,elapsed=train(data,ids,torch.arange(50000,device=device),False)
        torch.save(model.state_dict(),DEST/'catalog.pt')
        np.save(DEST/'pretrain.npy',elapsed)
        del model
    fold=np.load(OUT/'crossfit.npz')['fold']
    for k in [4,0,1,2,3]:
        path=DEST/f'vectors{k}.npz'
        if path.exists():continue
        tr=np.flatnonzero(fold!=k)
        ev=np.flatnonzero(fold==k) if k!=4 else np.arange(N,len(data['review']))
        assert not np.intersect1d(tr,ev).size
        model,elapsed=train(data,ids,torch.as_tensor(tr,device=device),True)
        torch.save(model.state_dict(),DEST/f'paired{k}.pt')
        t=time.perf_counter()
        d,q=encode(model,data)
        assert torch.isfinite(d).all() and torch.isfinite(q).all()
        ranks=torch.cat([(a@d.T).topk(300,dim=1).indices for a in q[ev,0].split(256)])
        sync()
        np.savez(path,docs=d.half().cpu().numpy(),q=q.half().cpu().numpy(),rank=ranks.int().cpu().numpy(),
                 ev=ev,train=elapsed,inference=time.perf_counter()-t,
                 peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else np.nan)
        print('fold',k,'rows',len(ev),flush=True)
        del model,d,q

if __name__=='__main__':run()

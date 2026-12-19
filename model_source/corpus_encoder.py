"""v428. Three-layer contextual encoder initialized locally from scratch.
Paired stochastic denoising and symmetric source retrieval. No model downloads.
"""
import math,time,os,json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from corpus_pieces import corpus,OUT,L,N,DEV,VOCAB,PAD,MASK,SEP
SEED=304428
WIDTH=160
HEADS=4
EPOCHS=8
BATCH=128
def gpu(x):return torch.as_tensor(x,device='cuda')
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre=nn.LayerNorm(WIDTH)
        self.qkv=nn.Linear(WIDTH,WIDTH*3)
        self.proj=nn.Linear(WIDTH,WIDTH)
        self.ff=nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,384),
                              nn.GELU(),nn.Linear(384,WIDTH))
    def forward(self,x,mask):
        b,n,_=x.shape
        qkv=self.qkv(self.pre(x)).reshape(b,n,3,HEADS,-1).permute(2,0,3,1,4)
        h=F.scaled_dot_product_attention(*qkv.unbind(),attn_mask=mask[:,None,None,:])
        x=x+F.dropout(self.proj(h.transpose(1,2).reshape(b,n,WIDTH)),.08,self.training)
        return x+F.dropout(self.ff(x),.08,self.training)
class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.words=nn.Embedding(VOCAB,WIDTH,padding_idx=0)
        nn.init.normal_(self.words.weight,std=.035)
        self.pos=nn.Parameter(torch.randn(144,WIDTH)*.014)
        self.mix=nn.ModuleList([Block() for _ in range(3)])
        self.out=nn.LayerNorm(WIDTH)
        self.decode=nn.Sequential(nn.Linear(WIDTH,WIDTH),nn.GELU(),nn.LayerNorm(WIDTH))
        self.bias=nn.Parameter(torch.zeros(VOCAB))
        self.retrieval=nn.Linear(WIDTH,WIDTH,bias=False)
    def forward(self,t):
        mask=t>0
        x=(self.words(t)+self.pos[:t.size(1)]).to(torch.bfloat16)
        for h in self.mix:x=h(x,mask)
        y=self.out(x).float()
        pool=(y*mask.unsqueeze(2)).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
        return y,F.normalize(self.retrieval(pool).float())
    def corrupt(self,t):
        active=t>SEP
        b=t.size(0)
        loc=torch.rand(t.shape,device=t.device).masked_fill(~active,-1).topk(t.size(1)//6).indices
        hide=(torch.arange(loc.size(1),device=t.device)[None,:]<(active.sum(1,keepdim=True)+5)//6)
        labels=t.gather(1,loc)
        mask=hide & (torch.rand(labels.shape,device=t.device)<.95)
        noisy=t.scatter(1,loc,torch.where(mask,MASK,labels))
        seq,z=self(noisy)
        sel=seq[torch.arange(b,device=t.device)[:,None],loc]
        logits=F.linear(self.decode(sel),self.words.weight,self.bias)
        mlm=F.cross_entropy(logits.flatten(0,1),labels.masked_fill(~hide,-100).flatten().long(),
                             reduction='sum')/hide.sum().clamp(min=1)
        return z,mlm
    def objective(self,a,b):
        x,u=self.corrupt(a);y,v=self.corrupt(b)
        pair=x@y.T/.055
        rows=torch.arange(len(x),device=x.device)
        return torch.stack([.5*(u+v),.5*(F.cross_entropy(pair,rows)+F.cross_entropy(pair.T,rows))])
def samples(data,g):
    ids=torch.arange(50000,device='cuda')
    # Ignore empty body positives. Never mix two rows for one product in a batch.
    valid=ids[(data['body']>SEP).sum(1)>=6]
    batches=[]
    for code,size in enumerate([len(valid),N,N]):
        perm=torch.randperm(size,device='cuda')
        batches.extend((code,r) for r in perm.split(BATCH) if len(r)>=32)
    order=torch.randperm(len(batches)).tolist()
    for j in order:
        code,r=batches[j]
        u=torch.arange(96,device='cuda')[None,:]
        if code==0:
            p=valid[r]
            width=((data['body'][p]>0).sum(1)-96).clamp(min=0)
            start=(torch.rand_like(width,dtype=torch.float32)*(width+1)).long()
            a=data['title'][p]
            b=data['body'][p].gather(1,start[:,None]+u)
        else:
            p=g[r]
            perm=torch.rand((len(p),5),device='cuda').argsort(1)
            rev=data['review'][r[:,None],perm[:,:3]]
            b=rev[:,0] if code==1 else rev[:,1:,:48].reshape(len(p),96)
            a=data['title'][p]
        yield code,a,b,len(batches)
def arrays():
    z=np.load(OUT/'pieces.npz')
    return dict(title=gpu(z['title']),body=gpu(z['body']),review=gpu(z['review'][:N]))
def run():
    if (OUT/'encoder.pt').exists():return
    torch.manual_seed(SEED);torch.set_num_threads(3)
    torch.cuda.reset_peak_memory_stats()
    data=arrays();g=gpu(np.load(L/'layout.npz')['gold'][:N])
    model=Network().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02,fused=True)
    tmp=OUT/'next.tmp';resume=OUT/'resume.pt'
    elapsed=0.;first=0;curve=[]
    if resume.exists():
        z=torch.load(resume,map_location='cuda',weights_only=True)
        model.load_state_dict(z['model']);opt.load_state_dict(z['opt'])
        elapsed=z['seconds'];curve=z['curve'];first=len(curve)
        del z
    t=time.perf_counter()
    for e in range(first,EPOCHS):
        torch.manual_seed(SEED+e)
        losses=[[],[]]
        for j,(code,a,b,steps) in enumerate(samples(data,g)):
            frac=(e+(j+1)/steps)/EPOCHS
            lr=.001*min(1.,frac/.055)*(.10+.90*math.cos(.5*math.pi*frac)**2)
            opt.param_groups[0]['lr']=lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                terms=model.objective(a,b)
                loss=terms[0]+.85*terms[1]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            losses[int(code!=0)].append(terms.detach())
            if j==0 or (j+1)%200==0:
                print('epoch',e+1,'step',j+1,steps,'elapsed',round(time.perf_counter()-t),
                      'peak MiB',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        avg=torch.stack([torch.stack(l).mean(0) for l in losses])
        assert torch.isfinite(avg).all()
        row=dict(epoch=e+1,loss=avg.cpu().tolist(),seconds=time.perf_counter()-t+elapsed,
                 peak=float(torch.cuda.max_memory_allocated()/2**20))
        curve.append(row)
        torch.save(dict(model=model.state_dict(),opt=opt.state_dict(),curve=curve,seconds=row['seconds']),tmp)
        os.replace(tmp,resume)
        (OUT/'learning.json').write_text(json.dumps(curve,indent=2))
        print('epoch',e+1,'catalog and review objectives',avg.cpu().numpy().round(3).tolist(),flush=True)
    torch.save(dict(model=model.state_dict(),curve=curve),tmp)
    os.replace(tmp,OUT/'encoder.pt')
if __name__=='__main__':
    corpus();run()

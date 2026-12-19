"""Learn an asymmetric retrieval map on three frozen language layers.
Mix topic-level batches with siblings. Train on local fit pairs only.
"""
import time,os
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from threadpoolctl import threadpool_limits
from bert_contexts import load,timing,gpu
from pinned_bert import OUT,REV
from coherent_history import categories
from omitted_gate import ROOT,VIEWS,DEV,N,G,OUT as LOG,evaluate,historical,ranks,record,champion

CMD='python bert_contexts.py && python semantic_views.py'
SEED=304444

class Map(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared=nn.Linear(3*768,320,bias=False)
        self.query=nn.Linear(320,320,bias=False)
        nn.init.eye_(self.query.weight)
        self.gate=nn.Sequential(nn.Linear(320,48),nn.Tanh(),nn.Linear(48,1))
    def fields(self,x):
        return F.normalize(self.shared(F.dropout(x,.18,self.training)).float(),dim=-1)
    def forward(self,d,r):
        a,b=self.fields(d).unbind(1)
        doc=F.normalize(a+b)
        u=self.fields(r)
        z=F.normalize(self.query(u).float(),dim=-1)
        w=self.gate(z*12).squeeze(-1).float()
        # Define importance using each review's representation, never its index.
        q=F.normalize((z*(.10+.5*w.softmax(1)).unsqueeze(2)).sum(1))
        return doc,q,a,b,z

def preprocess():
    def pack(k):
        x=gpu(load(k,'vec'))
        # Exclude development and historical reviews from all corpus statistics.
        fit=x[:5*N] if k=='review' else x
        mu=fit.mean(0,dtype=torch.float32)
        for b in x.split(2048):
            b.copy_(F.normalize(b.float()-mu,dim=2))
        return x.flatten(1)
    return torch.stack([pack('title'),pack('body')],1),pack('review').view(-1,5,2304)

def train(d,r):
    path=OUT/'map.pt'
    net=Map().cuda()
    if path.exists():
        z=torch.load(path,weights_only=True)
        net.load_state_dict(z['model'])
        return net.eval(),z
    t=time.perf_counter()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,fused=True,weight_decay=.08)
    g=gpu(G[:N])
    leaf=gpu(categories())
    curve=[]
    def criterion(a,b):
        s=(a@b.T)/.048
        y=torch.arange(len(s),device='cuda')
        return .5*(F.cross_entropy(s,y)+F.cross_entropy(s.T,y))
    for e in range(12):
        opt.param_groups[0]['lr']=.0015 if e<8 else .0005
        order=torch.randperm(N,device='cuda')
        if e%3==2:
            # Group identical categories while randomizing their global order.
            groups=torch.rand(leaf.max().item()+1,device='cuda')
            order=order[groups[leaf[order]].argsort(stable=True)]
        losses=[]
        for rows in order.split(384):
            x=d[g[rows]];q=r[rows]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                doc,u,a,b,w=net(x,q)
                shuffle=torch.rand(w.shape[:2],device='cuda').argsort(1)
                views=w.gather(1,shuffle[:,:,None].expand_as(w))
                first=F.normalize(views[:,:2].sum(1))
                last=F.normalize(views[:,2:].sum(1))
                loss=criterion(u,doc)+.35*criterion(first,last)+.2*criterion(a,b)+.3*criterion(first,a)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),4.)
            opt.step()
            losses.append(loss.detach())
        curve.append(float(torch.stack(losses).mean()))
        assert np.isfinite(curve[-1])
    z=dict(model=net.state_dict(),train=time.perf_counter()-t,curve=curve)
    torch.save(z,OUT/'map.tmp')
    os.replace(OUT/'map.tmp',path)
    return net.eval(),z

@torch.inference_mode()
def retrieval(net,d,r):
    path=OUT/'dense.npz'
    if path.exists():return np.load(path)
    start=time.perf_counter()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        docs=F.normalize(torch.cat([net.fields(h).sum(1) for h in d.split(1024)]))
        full=[];singles=[]
        for h in r[N:].split(512):
            # Query encoding is independent of doc slots.
            _,q,_,_,w=net(d[:len(h)],h)
            full.append(q);singles.append(w)
    q=torch.cat(full)
    top=[]
    for b in q.split(96):
        rank=(b@docs.T).topk(300,dim=1).indices
        top.append(rank.int().cpu().numpy())
    np.savez(path,rank=np.vstack(top),docs=docs.half().cpu().numpy(),q=q.half().cpu().numpy(),
         singles=torch.cat(singles).half().cpu().numpy(),seconds=time.perf_counter()-start)
    return np.load(path)
class Evidence:
    def __init__(self):
        a=np.load(OUT/'dense.npz')
        self.d=gpu(a['docs']);self.q=gpu(a['q']);self.r=gpu(a['singles'])
    def __call__(self,p,q,k,v,dev):
        file=OUT/f'readout_{v}_{dev}.npz'
        if not file.exists():
            out=[]
            for j in range(0,len(p),64):
                sl=slice(j,j+64)
                u=gpu(q[sl]-N)
                d=self.d[gpu(p[sl])]
                s=d@self.r[u].transpose(1,2)
                f=d@self.q[u].unsqueeze(-1)
                out.append(torch.stack([f.squeeze(2),s.amax(2),s.amin(2)],2).float().cpu().numpy())
            np.savez(file,p=p,x=8*np.vstack(out))
        z=np.load(file);assert np.array_equal(z['p'],p)
        return z['x']
def run():
    torch.manual_seed(SEED);torch.set_num_threads(3);torch.cuda.reset_peak_memory_stats()
    d,r=preprocess()
    net,z=train(d,r)
    a=retrieval(net,d,r)
    del d,r,net
    sec,peak=timing()
    peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
    key='v444_contextual'
    pred=a['rank'][DEV:]
    _,g,base,_=champion()
    details=dict(revision=REV,loss=z['curve'])
    for v in VIEWS:
        other=ranks(np.load(LOG/'v439_repriced.npz')[v],g)
        own=ranks(pred,g)
        b=ranks(base[v],g)
        details[v]=dict(outside300=int(((own<=300)&(other>300)&(b>10)).sum()),
                        new_over_both=int(((own<=10)&(other>10)&(b>10)).sum()))
    record(key,dict.fromkeys(VIEWS,pred),CMD,'Verified BERT base, asymmetric retrieval with same-leaf distractors',
       dict(seconds=sec+float(a['seconds']),train=z['train'],peak=peak),details)
    fn=Evidence();key='v445_contextual_panel'
    report=evaluate(key,fn,CMD,'BERT semantic components on natural v392 panel',train=z['train'],peak=peak,
             extra=dict(revision=REV))
    if report['transfer']:
        historical('v446_contextual_market',fn,key,CMD,'Contextual map on competitive panel')
if __name__=='__main__':
    with threadpool_limits(3):run()

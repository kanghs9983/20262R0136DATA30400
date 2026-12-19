"""Review-to-title interaction network. No external language model.
Learn which supported and unsupported title tokens matter, conditional on
the review that mentioned them, from hard, out-of-group negatives.
"""
import time,os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from threadpoolctl import threadpool_limits
from alignment_inputs import OUT,N,DEV,negatives,prepare
from omitted_gate import evaluate,historical

CMD='python alignment_inputs.py && python alignment_kernel.py'
DEVICE='cuda'
EPOCHS=10
SEED=304408

class TokenMatch(nn.Module):
    def __init__(self):
        super().__init__()
        self.emission=nn.Sequential(nn.Linear(16,48),nn.SiLU(),nn.Linear(48,16),nn.SiLU())
        self.word=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,8))
        self.combine=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,data,queries,items):
        B,M=items.shape
        D=32
        q=data['q'][queries]
        d=data['d'][items]
        mask=d!=0
        qw=data['idf'][q]/6
        qv=data['emb'][q]
        dv=data['emb'][d]
        # Matrix multiplication is local to a query, shared over its candidate set.
        h=dv.reshape(B,M*D,-1)@qv.flatten(1,2).transpose(1,2)
        h=h.reshape(B,M,D,5,40)
        ex=(d[:,:,:,None,None]==q[:,None,None]) & (q[:,None,None]>0)
        maxes=h.amax(-1)
        exact=ex.any(-1)
        alt=h.masked_fill(ex,0.).amax(-1)
        ctx=F.normalize((qv.float()*qw.unsqueeze(-1)).sum(-2),dim=-1)
        cosine=(dv.reshape(B,M*D,-1)@ctx.to(dv.dtype).transpose(1,2)).reshape(B,M,D,5)
        dist=F.normalize((dv.float()*mask[:,:,:,None]).sum(-2),dim=-1)
        pair=dist@ctx.transpose(1,2)
        peer=(exact*mask[:,:,:,None]).sum(2,keepdim=True).expand(-1,-1,D,-1)
        votes=exact.sum(3,keepdim=True).expand_as(exact)
        length=(q!=0).sum(-1)[:,None,None,:].expand_as(exact)
        stats=torch.stack([maxes,alt,exact,cosine,peer/5,votes/3,length/40,
                           pair.unsqueeze(2).expand_as(exact)],-1)
        x=torch.cat([data['feats'][items].unsqueeze(3).expand(-1,-1,-1,5,-1),stats],-1)
        r=self.emission(x)
        a=r.mean(3);b=r.amax(3)
        w=self.word(torch.cat([a,b,a*b],-1)).float()*mask[:,:,:,None]
        supported=exact.any(-1)
        pooled=[w.sum(2)/mask.sum(-1,keepdim=True).clamp(min=1).sqrt(),
                w.amax(2),w.amin(2),(w*supported.unsqueeze(-1)).sum(2)]
        return self.combine(torch.cat(pooled,-1)).squeeze(-1).float()

def put(x):return torch.as_tensor(x,device=DEVICE)
def inputs():
    z=np.load(OUT/'inputs.npz')
    data={k:put(z[k]) for k in ('q','d','feats','idf')}
    vec=np.load(OUT/'catalog_svd.npy')
    data['emb']=put(np.vstack([np.zeros_like(vec[:1]),vec])).half()
    return data

def train(data,*,directory=OUT,architecture=TokenMatch):
    z=np.load(OUT/'train.npz')
    file=directory/'done.pt';last=directory/'resume.pt'
    model=architecture().to(DEVICE)
    if file.exists():
        result=torch.load(file,weights_only=True,map_location=DEVICE)
        model.load_state_dict(result['model'])
        return model.eval(),result
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.025,fused=True)
    p,s,y,valid=[put(z[k]) for k in ['p','s','r','ok']]
    assert len(p)==N
    selected=valid.nonzero().flatten()
    start=0;elapsed=0.;history=[]
    scaler=torch.amp.GradScaler('cuda',init_scale=256.)
    if last.exists():
        h=torch.load(last,weights_only=True,map_location=DEVICE)
        model.load_state_dict(h['model']);opt.load_state_dict(h['opt']);scaler.load_state_dict(h['scaler'])
        start=h['epoch'];elapsed=h['train'];history=h['loss']
    t=time.perf_counter()
    for e in range(start,EPOCHS):
        torch.manual_seed(SEED+e)
        model.train()
        order=selected[torch.randperm(len(selected),device=DEVICE)]
        losses=[]
        for grp in opt.param_groups:grp['lr']=float(.002*(.2+.8*np.cos(.5*np.pi*e/EPOCHS)**2))
        for idx in order.split(64):
            # Sample without replacement. Wide to hard curriculum.
            scores=s[idx]+(2.2 if e<3 else 1.05)*(-torch.empty_like(s[idx]).exponential_().log())
            scores.scatter_(1,y[idx,None].long(),float('inf'))
            cand=p[idx].gather(1,scores.topk(16).indices)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                logits=model(data,idx,cand)
                loss=F.cross_entropy(logits,torch.zeros(len(idx),dtype=torch.long,device=DEVICE))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            scaler.step(opt);scaler.update()
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean()))
        assert np.isfinite(history[-1])
        state=dict(model=model.state_dict(),epoch=e+1,loss=history,train=time.perf_counter()-t+elapsed,
                   peak=float(torch.cuda.max_memory_allocated()/2**20))
        temp=directory/'atomic.tmp'
        torch.save(dict(**state,opt=opt.state_dict(),scaler=scaler.state_dict()),temp)
        os.replace(temp,last)
        print('align',e+1,round(history[-1],4),round(state['train'],1),round(state['peak']),flush=True)
    torch.save(state if start<EPOCHS else {k:v for k,v in h.items() if k not in ('opt','scaler')},file)
    return model.eval(),torch.load(file,weights_only=True,map_location=DEVICE)

class Score:
    def __init__(self,net,data,directory=OUT):
        self.net=net;self.data=data;self.directory=directory
    @torch.inference_mode()
    def __call__(self,p,q,known,v,dev):
        f=self.directory/f'pred_{v}_{dev}.npz'
        if not f.exists():
            t=time.perf_counter()
            x=[]
            with torch.autocast('cuda',dtype=torch.float16):
                for j in range(0,len(q),6):
                    sl=slice(j,j+6)
                    x.append(self.net(self.data,put(q[sl]),put(p[sl])).cpu().numpy())
            x=np.vstack(x)
            assert np.isfinite(x).all()
            np.savez(f,p=p,q=q,x=x,seconds=time.perf_counter()-t)
        z=np.load(f)
        assert np.array_equal(p,z['p']) and np.array_equal(q,z['q'])
        return z['x'][:,:,None]
def run():
    negatives();prepare()
    torch.manual_seed(SEED);torch.set_num_threads(3)
    torch.cuda.reset_peak_memory_stats()
    data=inputs()
    model,result=train(data)
    fn=Score(model,data)
    key='v408_alignment'
    info=evaluate(key,fn,CMD,'Review-specific contextual matching with catalog spectral tokens',
            train=result['train'],peak=result['peak'],extra=dict(loss=result['loss'],epochs=result['epoch']))
    if info['transfer']:
        historical('v409_alignment_market',fn,key,CMD,'Contextual alignment transferred to v394 with competition')
if __name__=='__main__':
    with threadpool_limits(3):run()

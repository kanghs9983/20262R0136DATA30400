"""Train on the catalog. No query-to-query competition in inference.
Learn transferable evidence across axes instead of per-item direction weights.
The intervention gives two matched training baskets the same two products
and teaches which assignment explains both. The control learns one-way odds.
"""
import os,time,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from buyer_random_effects import FIT,signature,world,design,sha,commit,INDEX,source,save,threadpool_limits
from frontier_market import ROOT
from setwise_train import pace,thermal
ROOTX=ROOT/'exchange'
ROOTX.mkdir(exist_ok=True)
ARMS=('separate','exchange')
def path(s,a):return ROOTX/f'{s}_{a}.npz'
def excluded(s):return [int(i) for i in s]
def parts(i):return sorted(''.join(map(str,sorted((i,j)))) for j in range(4) if i!=j)+[str(i)]
def pause():
    if (ROOTX/'STOP').exists():raise InterruptedError('local stop requested')
    if (thermal() or 0)>=81:time.sleep(6)
    if (pace() or 0)>=84:raise InterruptedError('thermal wait')
def proof():return [sha(Path(__file__)),sha(FIT),*signature()]
def basis():
    data=np.load(FIT)
    assert data['proof'].tolist()==signature()
    g,donors,tr,d,r=world()
    torch.testing.assert_close(torch.tensor(donors),torch.tensor(data['donors']))
    a=torch.from_numpy(data['axis']).cuda()
    x=d@a
    y=r@a
    del d,r
    # Product-standardized principal axes in two views. No supervised
    # covariance, type lookup or reference-availability input.
    scale=x.square().mean((0,1)).sqrt().clamp_min(.0005)
    v=y[donors].square().mean((0,1)).sqrt().clamp_min(.0005)
    xn=(x/scale).clamp(-6,6)
    yn=(y/v).clamp(-7,7)
    del x,y
    diversity=(xn[:,0]-xn[:,1]).square().mean(0)
    mag=torch.stack([(scale*32).log(),(v*32).log(),diversity],1)
    plus=xn.mean(1)
    minus=(xn[:,0]-xn[:,1])/2
    idx=np.load(INDEX)
    assert np.array_equal(idx['q'],tr) and idx['source'].tolist()==source()
    item=torch.stack([plus,minus,plus.square()-1,minus.square(),plus*minus],2)
    return yn,mag,item.flatten(1).contiguous().half(),idx['p']

class Axis(nn.Module):
    def __init__(self):
        super().__init__()
        self.r=nn.Sequential(nn.Linear(4,12),nn.SiLU(),nn.Linear(12,6),nn.SiLU())
        self.v=nn.Sequential(nn.Linear(18,32),nn.SiLU(),nn.Linear(32,12),nn.SiLU(),nn.Linear(12,5))
        self.scales=nn.Parameter(torch.tensor([.24,-.024]))
        nn.init.zeros_(self.v[-1].weight)
        nn.init.zeros_(self.v[-1].bias)
    def forward(self,y,m):
        # Equivariant to sign changes of PCA vectors, invariant to buyer order.
        u=y.mean(1)
        std=y.std(1,unbiased=False)
        z=y*u[:,None]
        feat=torch.stack([z,y.abs(),(y-u[:,None]).abs(),(z<0).float()],3)
        a=self.r(feat)
        b=torch.cat([m[None].expand(len(y),-1,-1),
            torch.stack([u.abs(),std,y.abs().mean(1)],-1),a.mean(1),a.amax(1)],2)
        c=self.v(b)
        lin=u.unsqueeze(2)*(.12*c[:,:,:2]+torch.stack([self.scales[0],self.scales[0]*0]))
        quad=.025*c[:,:,2:]+torch.stack([self.scales[1],self.scales[1]*0,self.scales[1]*0])
        return torch.cat([lin,quad],2).flatten(1)

def plans(s):
    g,f,tr,b,h=design()
    drop=excluded(s)
    fit=np.sort(np.r_[np.where(f==0)[0],tr[~np.isin(b[tr],drop)]])
    pred=tr[np.isin(b[tr],drop)]
    assert len(np.unique(g[fit]))==len(fit) and not np.isin(g[pred],g[fit]).any()
    assert len(fit)+len(pred)==11519
    return fit,pred

def negatives(y,m,item,g,fit):
    # Only other fit products can be partners. Select nearest neighbors
    # by the entire cold catalog view. Positive index never returned.
    doc=F.normalize(item[g[fit]].view(len(fit),1024,5)[:,:,0].float(),dim=1)
    out=[]
    for j in range(0,len(doc),384):
        score=doc[j:j+384]@doc.T
        score[:,j:j+len(score)].fill_diagonal_(-10)
        out.append(score.topk(32,dim=1).indices)
    pos=torch.cat(out)
    assert (pos!=torch.arange(len(pos),device='cuda')[:,None]).all()
    return pos

def auxiliary(right,other,arm):
    if arm=='exchange':return F.softplus(-(right+other)*.5).mean()
    assert arm=='separate'
    return .5*(F.softplus(-right)+F.softplus(-other)).mean()

def train(s,arm,data,sig,verify):
    y,m,x,p=data
    fit,pred=plans(s)
    g,_,tr,b,_=design()
    torch.manual_seed(304660+int(s))
    net=Axis().cuda()
    out=path(s,arm)
    pt=out.with_suffix('.pt')
    inputs=[*sig,s,arm]
    torch.cuda.reset_peak_memory_stats()
    if not pt.exists():
        assert not verify
        start=time.perf_counter()
        touch=start
        top=negatives(y,m,x,g,fit)
        q=torch.tensor(fit,dtype=torch.long,device='cuda')
        target=torch.tensor(g[fit],dtype=torch.long,device='cuda')
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02,fused=True)
        history=[]
        for epoch in range(10):
            total=torch.zeros(2,device='cuda')
            for ix in torch.randperm(len(q),device='cuda').split(96):
                rival=top[ix,torch.randint(32,(len(ix),),device='cuda')]
                batch=torch.cat([ix,rival])
                opt.zero_grad(set_to_none=True)
                dots=net(y[q[batch]],m)
                scores=(dots.half()@x.T).float()
                ids=target[batch]
                nll=F.cross_entropy(scores,ids)
                twice=(scores.gather(1,ids[:,None])-scores.gather(1,ids.roll(len(ix))[:,None])).flatten()
                aux=auxiliary(*twice.chunk(2),arm)
                loss=nll+aux
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
                opt.step()
                total+=torch.stack([nll,aux]).detach()*len(ix)
                if time.perf_counter()-touch>15:
                    pause()
                    touch=time.perf_counter()
            if epoch==6:opt.param_groups[0]['lr']*=.25
            history.append((total/len(fit)).tolist())
            print('epoch',s,arm,epoch+1,np.round(history[-1],4),flush=True)
        tmp=pt.with_suffix('.tmp')
        torch.save(dict(inputs=inputs,net=net.state_dict(),history=history,commit=commit(),fit=time.perf_counter()-start,
                        peak=torch.cuda.max_memory_allocated()/2**20),tmp)
        tmp.rename(pt)
    obj=torch.load(pt,weights_only=True,map_location='cpu')
    assert obj['inputs']==inputs and len(obj['history'])==10
    net.load_state_dict(obj['net'])
    net.eval()
    rows=tr.searchsorted(pred)
    start=time.perf_counter()
    buff=[]
    with torch.inference_mode():
        first=y[pred[:2]]
        torch.testing.assert_close(net(first,m),net(first[:,[2,3,4,1,0]],m),atol=.00002,rtol=.00002)
        torch.testing.assert_close(net(first,m)[:1],net(first[:1],m),atol=.00002,rtol=.00002)
        for j in range(0,len(rows),96):
            a=slice(j,j+96)
            cand=torch.tensor(p[rows[a]],device='cuda',dtype=torch.long)
            scores=(net(y[pred[a]],m).half()@x.T).float()
            vals=scores.gather(1,cand)
            top=scores.topk(300,dim=-1)
            mass=torch.logsumexp(scores,dim=1)
            buff.append((vals.cpu().numpy(),top.indices.int().cpu().numpy(),mass.cpu().numpy()))
    v,rank,mass=map(np.concatenate,zip(*buff))
    results=dict(q=pred,v=v,top=rank,mass=mass,origin=sha(pt))
    assert np.isfinite(v).all() and np.isfinite(mass).all()
    if out.exists():
        z=np.load(out)
        for k,n in results.items():np.testing.assert_array_equal(z[k],n)
    else:
        assert not verify
        save(out,**results,nfit=len(fit),seconds=time.perf_counter()-start,train=obj['fit'],
            peak=max(obj['peak'],torch.cuda.max_memory_allocated()/2**20),commit=commit())
    print('checked',arm,s,len(fit),len(pred),round(obj['fit'],2),flush=True)

def execute(i,verify):
    sig=proof()
    data=basis()
    torch.cuda.empty_cache()
    for s in parts(i):
        for arm in ARMS:
            pause()
            train(s,arm,data,sig,verify)
            if not verify:train(s,arm,data,sig,True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):execute(int(sys.argv[1]),'--verify' in sys.argv)

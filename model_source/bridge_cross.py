"""Token competition reader. An observation must explain the query more
specifically than other credible candidates. No cross-query attention."""
import math,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from bridge_context import C,D,DIM,DEPTH,STEPS,REV,N
from bridge_fit import sha,save,design,SEED,BASE,threadpool_limits
from arena_learn import inclusion
from bridge_slates import CMD

WIDTH=50
BATCH=24
ARMS=('softmax','subset','conditional')
EPOCHS=2

def states(role):
    length,width={'q':(5*N,20),'d':(50000,32),'v':(4000,20)}[role]
    x=torch.empty((length,width,DIM),device='cuda',dtype=torch.float16)
    w=torch.empty((length,width),device='cuda',dtype=torch.int32)
    done=np.zeros(length,bool)
    for a in range(0,length,STEPS):
        z=np.load(C/f'{role}{a}.npz')
        assert z['depth']==DEPTH and str(z['revision'])==REV
        ix=z['ix']
        assert len(np.unique(ix))==len(ix) and not done[ix].any()
        x[ix]=torch.as_tensor(z['v'],device='cuda')
        w[ix]=torch.as_tensor(z['ids'].astype('i'),device='cuda')
        done[ix]=1
    assert done.all()
    return x,w

class Inputs:
    def __init__(self,dev=False):
        q,u=states('v' if dev else 'q')
        self.q=q.view(-1,100,DIM)
        self.u=u.view(-1,100)
        self.doc,self.word=states('d')
        self.idf=torch.as_tensor(np.load(C/'idf.npz')['w'],device='cuda')/10
        self.origin=N if dev else 0

class Reader(nn.Module):
    def __init__(self,conditional):
        super().__init__()
        self.conditional=conditional
        self.key=nn.Linear(DIM,32,bias=False)
        self.ask=nn.Linear(DIM,32,bias=False)
        self.value=nn.Linear(DIM,16,bias=False)
        self.focus=nn.Linear(DIM,16,bias=False)
        self.contrast=nn.Sequential(nn.Linear(24,16),nn.SiLU(),nn.Linear(16,8),nn.SiLU())
        self.vote=nn.Sequential(nn.Linear(16,16),nn.SiLU())
        self.judge=nn.Sequential(nn.Linear(48+4,32),nn.SiLU(),nn.Linear(32,1,bias=False))
        nn.init.zeros_(self.judge[-1].weight)

    def forward(self,data,q,p,prior,known,drop=False):
        n,k=p.shape
        a=data.q[q-data.origin]
        d=data.doc[p]
        ids=data.u[q-data.origin]
        word=data.word[p]
        salient=data.idf[ids]
        valid=ids!=0
        # Each contextual review piece aligns to each rival's actual catalog
        # tokens. The frozen contextual path and the learned path are separate.
        with torch.autocast('cuda',dtype=torch.float16):
            lookup=self.ask(a.float())[:,None]@self.key(d.float()).transpose(-1,-2)
            cosine=a[:,None]@d.transpose(-1,-2)
            same=(ids[:,None,:,None]==word[:,:,None,:])&(word[:,:,None,:]!=0)
            att=cosine*6+lookup*3+same.half()*2
            att=att.masked_fill(word[:,:,None,:]==0,-100.)
            att=att.softmax(-1)
            values=att@self.value(d.float())
            product=values*self.focus(a.float())[:,None]
            exact=same.any(3).half()
            hit=(att*cosine).sum(3)
            peak=cosine.amax(3)
            concentration=att.amax(3)
            del att,lookup,same,cosine
            st=torch.stack((peak,hit,exact,concentration),3)
            # For each observation, remove support that is available from other
            # likely products. Soft competition uses no label or target masking.
            ref=(prior if self.conditional else torch.zeros_like(prior)).softmax(1)
            back=(ref[:,:,None,None].half()*st).sum(1,keepdim=True)
            joint=self.contrast(torch.cat([st,st-back,product*16],3))
            joint=joint.view(n,k,5,20,8)
            w=(salient*valid).view(n,1,5,20,1)
            avg=(joint*w.half()).sum(3)/w.sum(3).clamp_min(.1).half()
            high=(joint*(w>0)).amax(3)
            vote=self.vote(torch.cat((avg,high),3))
            text=torch.cat((vote.mean(2),vote.amax(2),vote.amin(2)),2)
            if drop:text=torch.zeros_like(text)
            aux=torch.stack([known.float(),prior/4,(prior-prior[:,9:10])/3,
                             known.float().mean(1,keepdim=True).expand_as(prior)],2)
            if not self.conditional:aux=torch.zeros_like(aux)
            adjustment=self.judge(torch.cat((text,aux.half()),2)).float().squeeze(2)
        return prior+adjustment

def slates(stage,root=D):
    z=np.load(root/f'slate_{stage}.npz')
    assert z['panel']==sha(BASE/'panel.npz')
    q,p,k,score=[z[key] for key in ('q','p','k','prior')]
    assert np.array_equal(*np.split(q,2)) and len(q)==len(np.unique(q))*2
    assert (np.diff(score,axis=1)<=0).all()
    inp=[torch.as_tensor(a,device='cuda') for a in (q,p[:,:WIDTH],score[:,:WIDTH],k[:,:WIDTH])]
    return (q,p,k,score),inp

@torch.inference_mode()
def predict(model,data,inp,drop=False):
    model.eval()
    out=[]
    for i in range(0,len(inp[0]),BATCH):
        inputs=[a[i:i+BATCH] for a in inp]
        y=model(data,*inputs,drop=drop)
        if i==0:
            # Preserve the ninth-index cutoff while permuting all other positions.
            pp=torch.arange(WIDTH,device='cuda')
            pp[:9]=pp[:9].flip(0);pp[10:]=pp[10:].flip(0)
            x=[inputs[0],*(a[:,pp] for a in inputs[1:])]
            paired=model(data,*x,drop=drop)
            torch.testing.assert_close(y[:,pp],paired,atol=.012,rtol=.002)
            torch.testing.assert_close(y[:1],model(data,*[a[:1] for a in inputs],drop=drop),atol=.012,rtol=.002)
        out.append(y.cpu().numpy())
    scores=np.concatenate(out)
    assert np.isfinite(scores).all()
    return scores

def train(root=D,arms=ARMS):
    torch.set_num_threads(3)
    g,f,tr,b,h=design()
    (q,p,_,_),inp=slates('train',root)
    (ev,_,_,_),dev=slates('reserve',root)
    assert not np.intersect1d(g[q],g[ev]).size and (f[ev]==3).all()
    assert np.array_equal(q,np.tile(tr,2))
    event=p[:,:WIDTH]==g[q,None]
    y=np.where(event.any(1),event.argmax(1),-1)
    target=torch.as_tensor(y,device='cuda')
    rng=np.random.default_rng(SEED+211)
    choice=rng.integers(0,2,len(tr))
    schedule=[]
    for epoch in range(EPOCHS):
        mask=np.arange(len(tr))+len(tr)*((choice+epoch)%2)
        schedule.append(rng.permutation(mask[y[mask]>=0]))
    used=np.concatenate(schedule)
    assert np.array_equal(np.sort(used),np.flatnonzero(y>=0))
    print('natural lists',len(used),len(np.unique(q[used])),flush=True)
    data=Inputs()
    for arm in arms:
        file=root/f'cross_{arm}.npz'
        if file.exists():continue
        torch.manual_seed(SEED+212)
        net=Reader(arm=='conditional').cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.02,fused=True)
        scale=torch.amp.GradScaler('cuda',init_scale=256)
        losses=[]
        start=time.perf_counter()
        for order in schedule:
            total=torch.zeros((),device='cuda')
            for j in range(0,len(order),BATCH):
                idx=torch.as_tensor(order[j:j+BATCH],device='cuda')
                opt.zero_grad(set_to_none=True)
                z=net(data,*[a[idx] for a in inp])
                if arm=='subset':loss=inclusion(z,target[idx]).mean()
                else:loss=F.cross_entropy(z,target[idx])
                scale.scale(loss).backward()
                scale.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
                scale.step(opt);scale.update()
                total+=loss.detach()*len(idx)
            losses.append(total.item()/len(order))
            assert np.isfinite(losses[-1])
            print(arm,len(losses),round(losses[-1],5),round(time.perf_counter()-start,1),flush=True)
        fit=time.perf_counter()-start
        t=time.perf_counter()
        score=predict(net,data,dev)
        elapsed=time.perf_counter()-t
        null=predict(net,data,dev,True) if arm=='conditional' else dev[2].cpu().numpy()
        cp=root/f'cross_{arm}.pt'
        if cp.exists():
            old=torch.load(cp,weights_only=True)
            for key,x in net.state_dict().items():torch.testing.assert_close(old[key],x)
        else:torch.save(net.state_dict(),cp)
        save(file,score=score,mask=null,fit=fit,infer=elapsed,ev=ev,train=used,loss=losses,
             peak=torch.cuda.max_memory_allocated()/2**20,model=sha(cp))
if __name__=='__main__':
    with threadpool_limits(2):train()

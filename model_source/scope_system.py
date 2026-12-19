"""One pass from the OOF retrieval panel to the selected list.
Cold item probabilities and the budget assigned to that group are trained together.
No trained in-sample score or selected hard negative is passed in as a feature.
"""
import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scope_fit import D,train_inputs,Inputs,SEED,sha,save,threadpool_limits,design
from bridge_cross import Reader
from bridge_nested import parts
from link_train import Link,index,attach
from lifecycle_fit import D as LIFE,Lifecycle,data,W

BATCH=24
EPOCHS=3
def combine(memory,temporal,known):
    # The derivative of changing a single item changes all other conditional odds.
    def logmass(s):return s.masked_fill(known,-1.e8).logsumexp(1,keepdim=True)
    return torch.where(known,memory,temporal+(logmass(memory)-logmass(temporal)))

class System(nn.Module):
    def __init__(self,width,aligned):
        super().__init__()
        self.marks=Link(False)
        self.age=Lifecycle(width)
        self.reader=Reader(True)
        self.aligned=aligned
        self.binding=nn.Sequential(nn.Linear(24,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU())
        self.decide=nn.Sequential(nn.Linear(36,16),nn.SiLU(),nn.Linear(16,1,bias=False))
        nn.init.zeros_(self.decide[-1].weight)

    def forward(self,text,q,p,prior,cx,rev,edge,mark,styles,dates):
        # Observe pre-pooling hidden states. The originals and their checkpoints are untouched.
        states=[]
        def capture(_module,_input,out):
            states.append(out)
        h1=self.marks.base.read.register_forward_hook(capture)
        h2=self.reader.vote.register_forward_hook(capture)
        try:
            mem=self.marks(prior,cx,rev,edge,F.pad(mark,(0,16)))
            when,ll=self.age(prior,cx,rev,edge,styles[p],dates[q])
            known=cx[:,:,3]>0
            joint=combine(mem,when,known)
            # Sort the internal distribution for Reader's cutoff, then restore order.
            order=joint.argsort(1,descending=True)
            take=lambda z:z.gather(1,order)
            z=self.reader(text,q,take(p),take(joint),take(known))
        finally:
            h1.remove();h2.remove()
        inverse=order.argsort(1)
        semantic,tokens=states
        t=tokens.float().gather(1,inverse[:,:,None,None].expand_as(tokens))
        if not self.aligned:t=t.roll(1,2)
        v=self.binding(torch.cat([semantic,t],3))
        a=self.decide(torch.cat((v.mean(2),v.amax(2),v.amin(2)),2)).squeeze(2)
        return z.gather(1,inverse)+a,ll

def pack(i,sources):
    train,held,_=data(i)
    (q,p,_,_),_=train
    (ev,d,_,_),_=held
    g,f,tr,b,h=design()
    assert not np.intersect1d(g[q],g[ev]).size and (f[q]<3).all()
    assert np.array_equal(np.unique(q),tr[b[tr]!=i])
    if i<4:
        # Includes verification of the separate nested judge and memory exclusions.
        w,pp,_,_=train_inputs(i)
        assert np.array_equal(w,q) and np.array_equal(p[:,:50],pp)
        assert np.array_equal(np.unique(ev),tr[b[tr]==i])
        raw=attach(train,parts(i),'inner'+str(i),sources[0])
        target=attach(held,[2*i,2*i+1],'out',sources[0])
    else:
        assert (f[ev]==3).all()
        raw=attach(train,range(8),'out',sources[0])
        target=attach(held,[8],'out',sources[1])
    def cast(z):return torch.as_tensor(z,device='cuda',dtype=torch.long)
    # Link(False) consumes only the first nine values. Replace the other sixteen.
    def wrap(x,items,arr):
        return (cast(x),cast(items[:,:W]),*arr[:-1],arr[-1][...,:9].contiguous())
    return wrap(q,p,raw),wrap(ev,d,target),d,held[0][2]

def fit(i,arm,text,styles,dates,sources):
    path=D/f'{arm}{i}.npz'
    if path.exists():
        assert np.load(path)['model']==sha(path.with_suffix('.pt'))
        return
    assert arm in ['coupled','rotated']
    inp,tst,items,known=pack(i,sources)
    x,p=[a.cpu().numpy() for a in inp[:2]]
    n=len(x)//2
    assert np.array_equal(*np.split(x,2))
    gold=design()[0][x]
    ok=p==gold[:,None]
    natural=np.flatnonzero(ok.any(1))
    y=torch.as_tensor(ok.argmax(1),device='cuda')
    torch.manual_seed(SEED+508)
    net=System(styles.size(1),arm=='coupled').cuda()
    rng=np.random.default_rng(SEED+506)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.02,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=256)
    start=time.perf_counter()
    trace=[]
    for epoch in range(EPOCHS):
        total=torch.zeros(2,device='cuda')
        order=rng.permutation(natural)
        for u in range(0,len(order),BATCH):
            sl=torch.as_tensor(order[u:u+BATCH],device='cuda')
            gold_idx=y[sl]
            opt.zero_grad(set_to_none=True)
            pred,ll=net(text,*[a[sl] for a in inp],styles,dates)
            cost=F.cross_entropy(pred,gold_idx)
            auxiliary=-ll[torch.arange(len(sl),device='cuda'),gold_idx].sum(1).mean()
            scale.scale(cost+auxiliary).backward()
            scale.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            scale.step(opt);scale.update()
            total+=torch.stack([cost.detach(),auxiliary.detach()])*len(sl)
        trace.append((total/len(order)).tolist())
        assert np.isfinite(trace[-1]).all()
        print(arm,i,epoch+1,np.round(trace[-1],3),round(time.perf_counter()-start,1),flush=True)
    seconds=time.perf_counter()-start
    net.eval()
    started=time.perf_counter()
    out=[]
    with torch.no_grad():
        for l in range(0,len(tst[0]),BATCH):
            batch=tuple(a[l:l+BATCH] for a in tst)
            s=net(text,*batch,styles,dates)[0]
            if not l:
                solo=net(text,*[a[:1] for a in batch],styles,dates)[0]
                torch.testing.assert_close(s[:1],solo,rtol=.004,atol=.015)
                perm=(batch[0],*[a.flip(1) for a in batch[1:]])
                rev=net(text,*perm,styles,dates)[0]
                torch.testing.assert_close(s,rev.flip(1),rtol=.004,atol=.015)
            out.append(s.cpu().numpy())
    arr=np.concatenate(out)
    assert np.isfinite(arr).all()
    cp=path.with_suffix('.pt')
    if cp.exists():
        old=torch.load(cp,weights_only=True)
        for key,v in net.state_dict().items():torch.testing.assert_close(v,old[key])
    else:torch.save(net.state_dict(),cp)
    save(path,q=x,ev=tst[0].cpu().numpy(),p=items,k=known,score=arr,fit=natural,loss=trace,
         model=sha(cp),seconds=seconds,infer=time.perf_counter()-started,
         peak=torch.cuda.max_memory_allocated()/2**20)

def run(arm,outer):
    torch.set_num_threads(2)
    if all((D/f'{arm}{i}.npz').exists() for i in outer):return
    text=Inputs()
    z=np.load(LIFE/'fields.npz')
    assert np.array_equal(z['donor'],np.where(design()[1]==0)[0])
    t=lambda x:torch.as_tensor(x,device='cuda')
    styles,dates=t(z['x']),t(z['y'])
    sources=index('train'),index('reserve') if 4 in outer else None
    for i in outer:fit(i,arm,text,styles,dates,sources)

if __name__=='__main__':
    with threadpool_limits(2):run('coupled',range(4))

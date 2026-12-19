"""A single hard slate per product. Exact fixed-size set likelihood, no swap policy."""
import time, json, itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from arena_input import D,M,K,SEED,split,save,threadpool_limits,sha
from arena_teacher import read,assignments
from arena_clock import features

WIDTH=64
NAMES=['choice','joint_ce','joint_margin','joint_set','independent_set','scrambled_set']
def inclusion(s,y,k=10):
    # Distribution over *unordered* k-subsets with probability proportional to
    # exp(sum scores). Excluding y gives Z_k, including y gives exp(s_y)*Z_(k-1).
    # Prefix log elementary symmetric polynomials, without replacement.
    keep=torch.arange(s.shape[1],device=s.device)[None]!=y[:,None]
    other=s[keep].view(len(s),-1)
    v=other
    for j in range(1,k+1):
        u=torch.logcumsumexp(v,1)
        if j==k-1:den=u[:,-1]
        if j<k:v=u[:,:-1]+other[:,j:]
    return F.softplus(u[:,-1]-den-s.gather(1,y[:,None]).squeeze(1))

def check():
    torch.manual_seed(SEED)
    s=torch.randn(4,12,dtype=torch.double,requires_grad=True)
    y=torch.tensor([0,5,9,11])
    z=torch.tensor(list(itertools.combinations(range(12),10)))
    true=-(s[:,z].sum(2).softmax(1)*(z[None]==y[:,None,None]).any(2)).sum(1).log()
    a=inclusion(s,y)
    torch.testing.assert_close(a,true)
    torch.testing.assert_close(torch.autograd.grad(a.sum(),s)[0],torch.autograd.grad(true.sum(),s)[0])
    m=Decision(14,11,True).eval()
    x=torch.randn(4,64,14)
    r=torch.randn(4,64,5,11)
    b=torch.randn(4,64)
    nn.init.normal_(m.head[-1].weight)
    j=torch.randperm(64)
    torch.testing.assert_close(m(x,r,b)[:,j],m(x[:,j],r[:,j][:,:,torch.randperm(5)],b[:,j]),atol=2e-5,rtol=1.e-5)
    print('exact subset and gradient, permutation checks passed')

class Decision(nn.Module):
    def __init__(self,d,h,joint):
        super().__init__()
        self.joint=joint
        self.bid=nn.Sequential(nn.Linear(h,32),nn.SiLU(),nn.Linear(32,12))
        self.value=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,16))
        self.head=nn.Sequential(nn.Linear(d+48,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.15),
                                nn.Linear(96,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,r,prior):
        bid=self.bid(r)
        # A candidate must account for evidence not explained by the rival pool.
        # Compete separately per witness and latent observation, with a null bidder.
        if self.joint:
            cost=torch.logsumexp(torch.cat([bid,torch.zeros_like(bid[:,:1])],1),1,keepdim=True)
            exclusive=torch.exp(bid-cost)*bid.shape[1]
        else:exclusive=torch.zeros_like(bid)
        v=self.value(torch.cat([bid,exclusive],3))
        stats=torch.cat([v.mean(2),v.amax(2),v.amin(2)],2)
        return prior+self.head(torch.cat([x,stats],2)).squeeze(2)

def get_inputs():
    g,f=split()
    s=read()
    rows=np.where(f>0)[0]
    order=np.argsort(-s[rows],axis=1,kind='stable')
    sel=order[:,:WIDTH]
    z=np.load(D/'gallery.npz')
    p,raw=z['p'],z['raw']
    prior=s[rows[:,None],sel]
    clock=dict(np.load(D/'clock.npz'))
    xlist=[];rlist=[]
    for i in range(0,M,400):
        w=np.flatnonzero((rows>=i)&(rows<i+400))
        if not len(w):continue
        a=np.load(D/f'fields{i}.npz')
        q=rows[w]
        j=sel[w]
        rlist.append(a['r'][(q-i)[:,None],j].astype('f'))
        x=a['x'][(q-i)[:,None],j].astype('f')
        xlist.append(np.concatenate((raw[q[:,None],j],x,features(q,p[q[:,None],j],clock)),axis=2))
    x=np.vstack(xlist)
    r=np.vstack(rlist)
    base=np.stack([prior,prior-prior[:,9:10],prior-prior[:,:1],
                   np.broadcast_to(prior[:,9:10],prior.shape)],2)
    x=np.concatenate((base,x),2)
    # Scale strictly on decision fit products. No pooled statistics at inference.
    stats={}
    for key,a in zip(('x','r'),(x,r)):
        axes=tuple(range(a.ndim-1))
        fit=a[f[rows]<3]
        stats[key+'mu']=fit.mean(axes)
        stats[key+'sd']=fit.std(axes).clip(.0001)
        a-=stats[key+'mu']
        a/=stats[key+'sd']
        np.clip(a,-7,7,out=a)
    if not (D/'scales.npz').exists():save('scales',**stats)
    return rows,order,x,r,prior

def run():
    check()
    if (D/'decision.npz').exists():return
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.cuda.reset_peak_memory_stats()
    g,f=split()
    rows,order,x,r,prior=get_inputs()
    p=np.load(D/'gallery.npz')['p'][rows]
    tr=np.flatnonzero(f[rows]<=2)
    assert np.array_equal(rows[tr],assignments(f)[0])
    hit=p[tr[:,None],order[tr,:WIDTH]]==g[rows[tr],None]
    target=np.full(len(rows),-1,dtype='i8')
    target[tr]=np.where(hit.any(1),hit.argmax(1),-1)
    train=tr[hit.any(1)]
    assert (f[rows[train]]<3).all()
    put=lambda a:torch.as_tensor(a,device='cuda')
    x,r,b,y=map(put,(x,r,prior,target))
    scores=[prior]
    times=[];infer=[]
    for mode in NAMES[1:]:
        torch.manual_seed(SEED)
        rng=np.random.default_rng(SEED+5)
        model=Decision(x.shape[2],r.shape[3],mode!='independent_set').cuda()
        rr=r
        if mode=='scrambled_set':
            # Preserve each listing's five observations but destroy witness alignment.
            gen=torch.Generator(device='cuda').manual_seed(SEED+80)
            perm=torch.rand(r.shape[:3],device='cuda',generator=gen).argsort(2)
            rr=torch.gather(r,2,perm[...,None].expand_as(r))
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
        torch.cuda.synchronize()
        start=time.perf_counter()
        for epoch in range(9):
            for batch in np.array_split(rng.permutation(train),int(np.ceil(len(train)/128))):
                j=put(batch)
                s=model(x[j],rr[j],b[j])
                t=y[j]
                if mode=='joint_ce':
                    loss=F.cross_entropy(s,t)
                elif mode=='joint_margin':
                    gold=s.gather(1,t[:,None])
                    wrong=s.scatter(1,t[:,None],-torch.inf).topk(10,1).values[:,9:10]
                    loss=F.softplus(wrong-gold+.25).mean()
                else:loss=inclusion(s,t).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter()-start)
        torch.save(model.state_dict(),D/f'{mode}.pt')
        t=time.perf_counter()
        model.eval()
        with torch.no_grad():
            s=torch.cat([model(x[l:l+128],rr[l:l+128],b[l:l+128]) for l in range(0,len(x),128)]).cpu().numpy()
        infer.append(time.perf_counter()-t)
        assert np.isfinite(s).all()
        scores.append(s)
        print(mode,'fit',round(times[-1],2),'predict',round(infer[-1],2),flush=True)
    save('decision',scores=np.array(scores),order=order,rows=rows,seconds=times,predict=infer,
         modes=NAMES,train=rows[train],peak=torch.cuda.max_memory_allocated()/2**20)

if __name__=='__main__':
    with threadpool_limits(3):run()

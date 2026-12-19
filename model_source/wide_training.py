"""Train on naturally occurring positive products from the whole slate.
Conditional sampling is confined to training. At test time the reader sees
every candidate exactly once, with no class-dependent offset.
"""
import time
from math import log
import torch
import torch.nn.functional as F
import numpy as np
from wide_mine import ROOT,THREE,path
from wide_choice import start,setup,FixedEffect,check,panels,score
from scope_fit import sha,save,design,tensors,schedule,SEED,threadpool_limits
from setwise_train import pace

FRONT=50
DRAW=14
def output(i):return ROOT/f'sampled{i}.npz'

def training(i):
    g,f,tr,b,h=design()
    q=np.tile(tr[b[tr]!=i],2)
    p=np.full((len(q),300),-1,'i')
    s=np.empty(p.shape,'f')
    k=np.empty(p.shape,bool)
    for j in range(4):
        if i==j:continue
        z=np.load(path(i,j))
        prefix=''.join(map(str,sorted(set(range(4))-{i,j})))
        assert list(z['models'])==[sha(THREE/f'{prefix}{tag}.pt') for tag in ['marks','age']]
        assert z['anchor']==sha(THREE/f'outer{i}_learn{j}.npz')
        where=b[q]==j
        # Inner rows are not necessarily sorted within each of the half panels.
        for dst,src in zip(np.split(np.flatnonzero(where),2),np.split(np.arange(len(z['q'])),2)):
            u=src[z['q'][src].argsort()]
            assert np.array_equal(q[dst],z['q'][u])
            p[dst],s[dst],k[dst]=z['p'][u],z['s'][u],z['k'][u]
    assert p.min()>=0 and (np.diff(np.sort(p,axis=1),axis=1)>0).all()
    assert np.isfinite(s).all() and (np.diff(s,axis=1)<=0).all()
    assert not np.intersect1d(g[q],g[tr[b[tr]==i]]).size
    return q,p,s,k

def sample(q,p,s,k):
    g=design()[0]
    y=p==g[q,None]
    # Keep the strongest 50 competitors, plus a uniform 14-subset of the
    # remaining 250, conditioned on including the target if it is there.
    key=np.random.default_rng(SEED+713).random((len(q),250))
    key[y[:,FRONT:]]=-1.
    picked=np.argpartition(key,DRAW-1,axis=1)[:,:DRAW]
    loc=np.c_[np.broadcast_to(np.arange(FRONT),(len(q),FRONT)),np.sort(picked,axis=1)+FRONT]
    choose=lambda a:np.take_along_axis(a,loc,axis=1)
    assert (np.diff(loc,axis=1)>0).all()
    assert np.array_equal(y.any(1),choose(y).any(1))
    return loc,(q,choose(p),choose(s),choose(k))

def fit(i,x,ev):
    dst=output(i)
    if dst.exists():
        assert np.load(dst)['model']==sha(dst.with_suffix('.pt'))
        return
    fit_rows(i,x,training(i),ev,dst)

def fit_rows(i,x,full,ev,dst):
    # A mirrored fold may use a strict subset of the original training
    # rows. Keep the sampler, architecture and inference path identical.
    cp=dst.with_suffix('.pt')
    if dst.exists():
        assert np.load(dst)['model']==sha(cp)
        return
    x.outer=i
    g=design()[0]
    assert not np.intersect1d(g[full[0]],g[ev[0]]).size
    check(x,i,full)
    check(x,i,ev)
    loc,block=sample(*full)
    q,p,s,k=block
    batches,y=schedule(q,p)
    train=np.concatenate(batches)
    inp=tensors(block)
    # Likelihood of drawing this set if a particular candidate were the
    # target, relative to an always-observed one: C(250,14)/C(249,13).
    logprob=torch.zeros(FRONT+DRAW,device='cuda')
    logprob[FRONT:]=log(250/DRAW)
    torch.manual_seed(SEED+212)
    net=FixedEffect('sibling_map').cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.02,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=256)
    history=[]
    t=time.perf_counter()
    for batch in batches:
        total=torch.zeros((),device='cuda')
        for j in range(0,len(batch),24):
            sl=torch.as_tensor(batch[j:j+24],device='cuda')
            optimizer.zero_grad(set_to_none=True)
            logits=net(x,*(v[sl] for v in inp))
            loss=F.cross_entropy(logits+logprob,y[sl])
            scale.scale(loss).backward()
            scale.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            scale.step(optimizer)
            scale.update()
            total+=loss.detach()*len(sl)
        history.append(total.item()/len(batch))
        assert np.isfinite(history[-1])
        pace()
    seconds=time.perf_counter()-t
    if cp.exists():
        old=torch.load(cp,map_location='cpu',weights_only=True)
        for key,v in net.state_dict().items():torch.testing.assert_close(v.cpu(),old[key])
    else:torch.save(net.state_dict(),cp)
    t=time.perf_counter()
    rows,items,values,known=ev
    order,out=score(net.eval(),x,rows,items,known,values,300)
    logits=np.take_along_axis(out,np.argsort(order,1),axis=1)
    elapsed=time.perf_counter()-t
    n=int((y>=FRONT).sum().item())
    save(dst,q=q,train=train,loc=loc[:,FRONT:].astype('i2'),ev=rows,p=items,scores=logits,
         tail=n,loss=history,seconds=seconds,infer=elapsed,model=sha(cp),
         inputs=[sha(path(i,j)) for j in range(4) if i!=j],peak=torch.cuda.max_memory_allocated()/2**20)
    print('outer',i,'seen',len(train),'beyond 50',n,'seconds',round(seconds,1),round(elapsed,1),flush=True)
    pace()

def run():
    (q,p,k,_),variants,_,_=panels()
    g,f,tr,b,h=design()
    x=start()
    setup(x)
    for i in range(4):
        ix=b[q]==i
        assert np.array_equal(q[ix],np.tile(tr[b[tr]==i],2))
        fit(i,x,(q[ix],p[ix],variants['anchored'][ix],k[ix]))
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

"""Outer-excluded full catalog training with explicit source labels for a dissenting buyer."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from torch.nn import functional as F
from many_bags import ROOT,partition,deadline
from scope_data import unpack,D
from identity_control import verified
from donor_reader import (PACK,CAT,trainable,stamp,vectors,checkpoint,load,setup,sanity,
                          embed,batch,isolate,pause,design,sha,commit,save,ROOTX,FileLock,threadpool_limits)
ARMS=('clean','conflict','repeat')
def path(i,t):return ROOT/f'dissent_{i}_{t}.pt'
def prediction(i,t):return ROOT/f'dissent_{i}_{t}.npz'
def source(i):
    return [sha(Path(__file__)),*stamp(),sha(CAT),verified(),sha(D/'title.npz'),
            sha(Path('many_bags.py')),sha(Path('identity_control.py')),i]

def splitbuyers(x):
    stop=np.flatnonzero(x==102)
    assert len(stop)==5
    return [x[a:b+1] for a,b in zip(np.r_[3,stop[:-1]+1],stop)]

def pollution(cat,g,fit,t,seed):
    # Resolve nearest different names within fit only. No held buyer in the index.
    docs=cat[g[fit]].float()
    near=[]
    for z in docs.split(512):
        near.append((z@docs.T).topk(32,dim=1).indices.cpu().numpy())
    rank=np.concatenate(near)
    ptr,ids=unpack('title')
    names=[ids[ptr[v]:ptr[v+1]].tobytes() for v in g[fit]]
    other=np.array([next(int(k) for k in rr if r!=k and names[r]!=names[k]) for r,rr in enumerate(rank)])
    assert np.all(g[fit]!=g[fit[other]])
    rng=np.random.default_rng(seed)
    pos,donor=rng.integers(5,size=(2,len(fit)))
    arr=np.zeros_like(t[fit])
    for j,k in enumerate(other):
        a=splitbuyers(t[fit[j]])
        b=splitbuyers(t[fit[k]])
        a[pos[j]]=b[donor[j]]
        packed=np.concatenate([t[fit[j],:3],*a])
        arr[j,:len(packed)]=packed
        assert np.array_equal(splitbuyers(arr[j])[pos[j]],b[donor[j]])
    assert np.all((arr==102).sum(1)==5)
    print('independent donor pool',len(np.unique(other)),len(fit),flush=True)
    return arr,other,pos

def readout(net,x,slot):
    valid,bias=isolate(x,False)
    z=net.embeddings(input_ids=x)
    for layer in net.encoder.layer:z=layer(z,attention_mask=bias)[0]
    z=z.float()
    first=F.normalize((z*valid[...,None]).sum(1))
    if slot is None:return first,None
    end=x.eq(102).long()
    belongs=(end.cumsum(1)-end==slot[:,None])&valid
    belongs[:,:3]=False
    assert (belongs.sum(1)>0).all()
    return first,F.normalize((z*belongs[...,None]).sum(1))

def stream_for(t,seed):
    rng=np.random.default_rng(seed)
    # Match lengths within one update without imposing a curriculum.
    order=np.argsort(np.count_nonzero(t,axis=1),kind='stable')
    seq=[order[a:a+12] for a in range(0,len(t),12)]
    return [seq[k] for k in rng.permutation(len(seq))]
def train(i,arm,fit,alltokens,g,cat,center,net,sig,check):
    seed=304134+i
    clean=arm=='clean'
    parent=None if clean else sha(path(i,'clean'))
    control=arm=='repeat'
    t=alltokens[fit]
    if not clean and not control:
        t,labels,slot=pollution(cat,g,fit,alltokens,seed)
    elif control:
        labels=np.arange(len(fit))
        slot=np.random.default_rng(seed).integers(5,size=len(fit))
    stream=stream_for(t,seed+int(not clean))
    file=path(i,arm)
    params=trainable(net)
    opt=torch.optim.AdamW(params.values(),lr=.0002 if clean else .00008,weight_decay=.01,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.)
    start=0;elapsed=0.
    if file.exists() or not clean:
        fresh=not file.exists()
        old=torch.load(path(i,'clean') if fresh else file,map_location='cpu',weights_only=True)
        assert old['src']==sig and old['arm']==('clean' if fresh else arm)
        load(net,old['state'])
        if fresh:assert old['done']==len(stream)
        else:
            assert old['parent']==parent
            start=old['done'];elapsed=old['elapsed']
            opt.load_state_dict(old['opt']);scaler.load_state_dict(old['amp'])
        del old
    if check:assert start==len(stream)
    if start==len(stream):return elapsed
    tic=time.perf_counter()
    print('reader',i,arm,len(fit),start,len(stream),flush=True)
    stats=[]
    target=torch.as_tensor(g[fit],device='cuda',dtype=torch.long)
    for j in range(start,len(stream)):
        if j%16==0:deadline();pause()
        opt.zero_grad(set_to_none=True)
        rows=stream[j]
        for lo in range(0,len(rows),6):
            r=rows[lo:lo+6]
            inp=batch(t,r)
            pos=None if clean else torch.tensor(slot[r],device='cuda')
            u,v=readout(net,inp,pos)
            def logits(a):return 32.*(F.normalize(a-center).half()@cat.T).float()
            s=logits(u)
            loss=F.cross_entropy(s,target[r])
            if not clean:
                aux=F.cross_entropy(logits(v),target[labels[r]])
                loss=(loss+.25*aux)/1.25
            scaler.scale(loss*(len(r)/len(rows))).backward()
            stats.append(torch.stack([loss.detach(),(s.detach().argmax(1)==target[r]).float().mean()]))
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
        if j==0:assert all(w.grad is not None for w in params.values()) and torch.isfinite(norm)
        scaler.step(opt);scaler.update()
        assert scaler.get_scale()>=.125
        if j==0 or (j+1)%40==0 or j+1==len(stream):
            metrics=torch.stack(stats).mean(0).cpu().numpy()
            assert np.isfinite(metrics).all()
            stats.clear()
            seconds=elapsed+time.perf_counter()-tic
            checkpoint(file,src=sig,parent=parent,arm=arm,done=j+1,elapsed=seconds,
                       state=params,amp=scaler.state_dict(),opt=opt.state_dict(),commit=commit())
            print('dissent',arm,j+1,len(stream),'loss/r1',metrics.round(4),'seconds',round(seconds,1),
                  'gpu',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    return seconds

@torch.no_grad()
def infer(net,i,t,q,arm,cat,center,key,elapsed,check):
    file=prediction(i,arm)
    ck=sha(path(i,arm))
    if file.exists():
        obj=np.load(file)
        assert obj['src'].tolist()==[str(s) for s in key] and obj['weight']==ck
        np.testing.assert_array_equal(q,obj['q'])
        if not check:return
    else:assert not check
    tic=time.perf_counter()
    order=np.argsort((t[q]>0).sum(1),kind='stable')
    y=np.empty((len(q),1024),'f')
    if check:order=order[::17]
    for start in range(0,len(order),8):
        if start%400==0:deadline();pause()
        ix=order[start:start+8]
        x=batch(t,q[ix])
        u=F.normalize(embed(net,x,False)-center)
        if not start:
            w=F.normalize(embed(net,batch(t,q[ix[:1]]),False)-center)
            assert (w*u[:1]).sum()>.9999
        y[ix]=u.cpu().numpy()
    if check:
        score=(obj['u'][order]*y[order]).sum(1)
        assert score.min()>.9999
        print(arm,'replay',len(order),round(float(score.min()),6),flush=True)
        return
    p=torch.cat([(z@cat.float().T).topk(300,1).indices.cpu() for z in torch.tensor(y,device='cuda').split(128)])
    save(file,q=q,u=y,p=p.numpy(),weight=ck,train_s=elapsed,infer_s=time.perf_counter()-tic,
         src=[str(s) for s in key],peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
    print('held ready',arm,len(q),flush=True)

def run(i,arms,check):
    torch.set_num_threads(2)
    key=source(i)
    fit,held=partition(i)
    g=design()[0]
    t=np.load(PACK)['fit']
    assert t.shape==(15199,308) and ((t==102).sum(1)==5).all()
    x=torch.tensor(vectors('fit',len(t)),device='cuda')
    mean=x[fit].mean(0)
    cat=F.normalize(torch.tensor(np.load(CAT),device='cuda').float().mean(1)).half()
    assert cat.shape==(50000,1024)
    for arm in arms:
        deadline()
        torch.cuda.reset_peak_memory_stats()
        net=setup()
        sanity(net,t,x,fit[:3])
        elapsed=train(i,arm,fit,t,g,cat,mean,net,key,check)
        infer(net,i,t,held,arm,cat,mean,key,elapsed,check)
        del net
        torch.cuda.empty_cache()

if __name__=='__main__':
    args=[v for v in sys.argv[2:] if v!='--verify']
    assert args and all(a in ARMS for a in args)
    with FileLock(str(ROOTX/'runner.lock'),timeout=1200),threadpool_limits(2):
        run(int(sys.argv[1]),args,'--verify' in sys.argv)

"""Generate the missing intermediate layer of honest OOF posteriors.
The same two decoder recipes as the existing RACE, trained on 2 of 4 folds.
Inputs to those recipes use a base judge fitted only on the opposite fold.
"""
import time,itertools
import numpy as np
import torch
from torch.nn import functional as F
from nest_panels import ROOT,folder
from nest_material import marks,wait
from bridge_fit import load,design,SEED,VIEWS,W,EPOCHS,sha,save,threadpool_limits
from bridge_nested import folder as two
from bridge_embed import N,R
from link_train import Link
from lifecycle_fit import D as LIFE,Lifecycle
from race_joint import fuse

def tensor(x):return torch.as_tensor(x,device='cuda')
def records(dest,block,meta,training):
    ids=[block*2,block*2+1]
    (q,p,k,s),obs=load(ids,dest,sha(dest/'calibration.npz'),prefix='train')
    g,f,tr,b,h=design()
    assert np.array_equal(np.unique(q),tr[b[tr]==block])
    stack=[]
    for view in VIEWS:
        for j in ids:
            u=np.load(dest/f'train{view}{j}.npz')
            bank=np.load(dest/f'{view}{j}.npz')['bank']
            idx=np.full(50000,-1,'i')
            idx[g[bank]]=bank
            ref=idx[u['p'][:,:W]]
            assert np.array_equal(ref>=0,u['k'][:,:W])
            assert not (h[bank]==(j^1)).any()
            mk=marks(view,u['q'],ref,meta)
            if training:assert np.array_equal(u['marks'],mk)
            stack.append(mk)
    return q,p,k,(*obs,tensor(np.concatenate(stack)).float())

def pairdata(r,k,meta):
    # r is the only supervised retrieval fit, k supplies learning examples.
    g,f,tr,b,h=design()
    dest=folder(r)
    wait(dest/f'trainalternate{2*k+1}.npz')
    assert (b[np.load(dest/'fit.npz')['train']]==r).all()
    for v in VIEWS:
        for j in [2*k,2*k+1]:
            bank=np.load(dest/f'{v}{j}.npz')['bank']
            assert ((f[bank]==0)|(b[bank]==r)|(h[bank]==j)).all()
    q,p,_,obs=records(dest,k,meta,True)
    return (tensor(q).long(),tensor(p[:,:W]).long(),*obs)

def mix(a,b):
    def zipviews(x,y):
        u,v=x.chunk(2)
        w,z=y.chunk(2)
        return torch.cat([u,w,v,z])
    return tuple(zipviews(x,y) for x,y in zip(a,b))

def forward(net,arm,inputs,style,event):
    q,p,prior,cx,rv,sem,marks0=inputs
    if arm=='marks':
        return net(prior,cx,rv,sem,F.pad(marks0,(0,16))),None
    return net(prior,cx,rv,sem,style[p],event[q])

def learn(pair,arm,obs,style,event):
    g,f,tr,b,h=design()
    q,p=[t.cpu().numpy() for t in obs[:2]]
    assert np.array_equal(*np.split(q,2)) and np.array_equal(np.unique(q),tr[np.isin(b[tr],pair)])
    n=len(q)//2
    pos=p==g[q,None]
    y=tensor(np.where(pos.any(1),pos.argmax(1),-1)).long()
    use=np.flatnonzero(pos.reshape(2,n,-1).any((0,2)))
    torch.manual_seed(SEED+56)
    rng=np.random.default_rng(SEED+56)
    net=(Link(False) if arm=='marks' else Lifecycle(style.size(1))).cuda()
    cp=ROOT/(''.join(map(str,pair))+arm+'.pt')
    hist=cp.with_suffix('.npz')
    if hist.exists():
        z=np.load(hist)
        assert z['model']==sha(cp) and np.array_equal(z['q'],q) and np.array_equal(z['train'],q[use])
        net.load_state_dict(torch.load(cp,weights_only=True))
        return net.eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.02,fused=True)
    trace=[]
    t=time.perf_counter()
    for epoch in range(EPOCHS):
        total=torch.zeros(2,device='cuda')
        order=rng.permutation(use)
        for s in range(0,len(order),64):
            units=tensor(order[s:s+64])
            idx=torch.cat((units,units+n))
            idx=idx[y[idx]>=0]
            opt.zero_grad(set_to_none=True)
            pred,ll=forward(net,arm,[x[idx] for x in obs],style,event)
            loss=F.cross_entropy(pred,y[idx])
            aux=loss.new_zeros(()) if ll is None else -ll[torch.arange(len(idx),device='cuda'),y[idx]].sum(1).mean()
            (loss+aux).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            total+=torch.stack([loss,aux]).detach()*len(idx)
        trace.append((total/pos.sum()).tolist())
    assert np.isfinite(trace).all()
    sec=time.perf_counter()-t
    if cp.exists():
        old=torch.load(cp,weights_only=True)
        for key,v in net.state_dict().items():torch.testing.assert_close(v,old[key])
    else:torch.save(net.state_dict(),cp)
    save(hist,q=q,train=q[use],seconds=sec,loss=trace,model=sha(cp))
    return net.eval()

@torch.inference_mode()
def decode(i,j,models,style,event,meta):
    memory_only=list(models)==['marks']
    prefix='memory' if memory_only else 'outer'
    dst=ROOT/f'{prefix}{i}_learn{j}.npz'
    if dst.exists():return
    g,f,tr,b,h=design()
    q,p,k,obs=records(two(i),j,meta,False)
    assert (b[q]==j).all()
    for v in VIEWS:
        for t in [2*j,2*j+1]:
            bank=np.load(two(i)/f'{v}{t}.npz')['bank']
            assert not (b[bank]==i).any()
    args=[tensor(q).long(),tensor(p[:,:W]).long(),*obs]
    result=[]
    t=time.perf_counter()
    for start in range(0,len(q),128):
        z=[a[start:start+128] for a in args]
        pred=[forward(net,arm,z,style,event)[0] for arm,net in models.items()]
        if not start:
            for (arm,net),arr in zip(models.items(),pred):
                first=forward(net,arm,[x[:1] for x in z],style,event)[0]
                torch.testing.assert_close(first,arr[:1],atol=.0001,rtol=.0001)
        result.append(torch.stack(pred).cpu().numpy())
    pred=np.concatenate(result,axis=1)
    s=pred[0] if memory_only else fuse(pred[0],pred[1],k[:,:W])
    order=np.argsort(-s,axis=1,kind='stable')
    take=lambda x:np.take_along_axis(x[:,:W],order,1)
    assert np.isfinite(s).all() and (np.diff(take(s),axis=1)<=0).all()
    save(dst,q=q,p=take(p),prior=take(s),k=take(k),seconds=time.perf_counter()-t)

def run():
    torch.set_num_threads(2)
    z=np.load(LIFE/'fields.npz')
    assert np.array_equal(z['donor'],np.where(design()[1]==0)[0])
    meta=np.load(R/'v332_family/local.npz')['meta'][:N]
    for pair in sorted(itertools.combinations(range(4),2),key=max):
        i,j=sorted(set(range(4))-set(pair))
        if all((ROOT/f'outer{a}_learn{b}.npz').exists() for a,b in [(i,j),(j,i)]):continue
        r,k=pair
        wait(folder(k)/f'trainalternate{2*r+1}.npz')
        data=mix(pairdata(k,r,meta),pairdata(r,k,meta))
        style,event=tensor(z['x']),tensor(z['y'])
        nets={arm:learn(pair,arm,data,style,event) for arm in ['marks','age']}
        del data
        decode(i,j,nets,style,event,meta)
        decode(j,i,nets,style,event,meta)
        print('decoder',pair,'excluded',i,j,flush=True)
        torch.cuda.empty_cache()

if __name__=='__main__':
    with threadpool_limits(2):run()

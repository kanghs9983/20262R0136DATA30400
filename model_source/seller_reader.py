"""Local product-to-review text training. No inverse link at inference to new queries."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from torch.nn import functional as F
from market_density import REPORT,read,SCALE,DOC
from many_bags import buyers,partition,deadline,ROOT,origin
from donor_reader import (verified,vectors,setup,embed,load,batch,trainable,checkpoint,
                          design,sha,pause,FileLock,ROOTX,save,commit,threadpool_limits)
TAU=SCALE[1]
def path(i):return ROOT/f'seller_{i}.pt'
def file(i):return ROOT/f'seller_{i}.npz'
def source():
    a=read(REPORT)
    assert a['single']['stable'] and not a['joint']['stable'] and TAU==16.
    assert a['src']==[sha(Path('market_density.py')),sha(DOC),*origin()]
    return [sha(Path(__file__)),sha(REPORT),sha(DOC),verified(),sha(Path('donor_reader.py'))]
def data(fit):
    v=buyers()[0]
    v-=v[fit].mean((0,1))
    v/=np.linalg.norm(v,axis=2,keepdims=True).clip(1.e-7)
    return v

def objective(v,bank,rows):
    # CE against the uniform distribution on all 5 positive review events.
    logits=TAU*(v.half()@bank).float()
    idx=rows[:,None]*5+torch.arange(5,device=v.device)
    score=logits.gather(1,idx).mean(1)
    loss=(torch.logsumexp(logits,1)-score).mean()
    return loss,(logits.argmax(1)//5==rows).float().mean()
def test_loss():
    a=torch.randn(4,16,device='cuda')*.1
    b=torch.randn(16,20,device='cuda').half()
    r=torch.arange(4,device='cuda')
    raw=TAU*(a.half()@b).float()
    actual=objective(a,b,r)[0]
    expected=F.cross_entropy(raw.repeat_interleave(5,0),torch.arange(20,device='cuda'))
    torch.testing.assert_close(actual,expected)
    # A different order of buyers within each listing must preserve the loss.
    torch.testing.assert_close(actual,objective(a,b.view(16,4,5).flip(2).flatten(1),r)[0])

def train(i,net,t,raw,bank,docids,key,check):
    ck=path(i)
    params=trainable(net)
    opt=torch.optim.AdamW(params.values(),lr=.0002,weight_decay=.01,fused=True)
    amp=torch.amp.GradScaler('cuda',init_scale=64.)
    order=np.argsort(np.count_nonzero(t[docids],1),kind='stable')
    groups=[order[j:j+16] for j in range(0,len(order),16)]
    schedule=np.random.default_rng(304140+i).permutation(len(groups))
    begin=0;elapsed=0.
    if ck.exists():
        old=torch.load(ck,map_location='cpu',weights_only=True)
        assert old['sig']==key and old['panel']==i
        load(net,old['state'])
        opt.load_state_dict(old['opt'])
        amp.load_state_dict(old['amp'])
        begin=old['done'];elapsed=old['elapsed']
        del old
    if check:assert begin==len(schedule)
    if begin==len(schedule):return elapsed
    center=raw.mean(0)
    tic=time.perf_counter()
    metrics=[]
    print('seller training',i,len(docids),bank.shape[1],len(schedule),flush=True)
    for j in range(begin,len(schedule)):
        if j%24==0:deadline();pause()
        group=groups[schedule[j]]
        opt.zero_grad(set_to_none=True)
        for lo in range(0,len(group),8):
            r=group[lo:lo+8]
            rep=F.normalize(embed(net,batch(t,docids[r]),False)-center)
            cost,retrieved=objective(rep,bank,torch.tensor(r,device='cuda'))
            amp.scale(cost*(len(r)/len(group))).backward()
            metrics.append(torch.stack([cost.detach(),retrieved]))
        amp.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
        if not j:assert torch.isfinite(norm) and all(w.grad is not None for w in params.values())
        amp.step(opt);amp.update()
        assert amp.get_scale()>=.125
        if j==0 or (j+1)%60==0 or j+1==len(groups):
            m=torch.stack(metrics).mean(0).cpu().numpy()
            assert np.isfinite(m).all()
            metrics.clear()
            sec=elapsed+time.perf_counter()-tic
            checkpoint(ck,done=j+1,panel=i,state=params,sig=key,opt=opt.state_dict(),amp=amp.state_dict(),
                       elapsed=sec,commit=commit())
            print('seller',j+1,'CE/positive',m.round(4),'s',round(sec,1),'gpu',
                  round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    return sec

def background(v,bank):
    scores=TAU*(v.half()@bank).float()
    return torch.logsumexp(scores,1)-np.log(bank.shape[1])
@torch.inference_mode()
def encode(i,net,t,raw,bank,fit,held,events,key,sec,check):
    dst=file(i)
    ck=sha(path(i))
    if dst.exists():
        z=np.load(dst)
        assert z['sig'].tolist()==key and z['weight']==ck
        np.testing.assert_array_equal(z['q'],held)
        if not check:return
    else:assert not check
    tic=time.perf_counter()
    center=raw.mean(0)
    original=F.normalize(raw-center)
    order=np.argsort(np.count_nonzero(t,axis=1),kind='stable')
    v=torch.empty_like(raw)
    if check:order=order[::107]
    for j in range(0,len(order),16):
        if j%800==0:deadline();pause()
        if j%8000==0:print('seller gallery',j,len(order),flush=True)
        ix=order[j:j+16]
        v[ix]=F.normalize(embed(net,batch(t,ix),False)-center)
        if j==0:
            sample=F.normalize(embed(net,batch(t,ix[:1]),False)-center)
            assert (sample*v[ix[:1]]).sum()>.9999
    if check:
        sim=(v[order].cpu().numpy()*z['v'][order]).sum(1)
        assert sim.min()>.9999
        # Verify against the sealed catalog itself to avoid mixing FP16 replay effects with normalizer errors.
        v=torch.tensor(z['v'],device='cuda')
    bias=torch.stack([torch.cat([background(block,bank) for block in xx.split(256)])
                      for xx in (original,v)])
    assert torch.isfinite(bias).all()
    a=torch.tensor(events[held].mean(1),device='cuda')
    p=[]
    for k,d in enumerate([original,v]):
        for normalize in (False,True):
            p.append(torch.cat([(TAU*(x@d.T)-float(normalize)*bias[k]).topk(300,1).indices.cpu()
                                for x in a.split(128)]).numpy())
    p=np.stack(p)
    if check:
        np.testing.assert_allclose(z['bias'],bias.cpu().numpy(),atol=1.e-5,rtol=1.e-4)
        np.testing.assert_array_equal(z['p'],p)
        print('verified',len(order),float(sim.min()),flush=True)
    else:
        assert v.shape==(50000,1024) and torch.isfinite(v).all()
        save(dst,v=v.cpu().numpy(),bias=bias.cpu().numpy(),q=held,p=p,weight=ck,sig=key,
             train_s=sec,seconds=time.perf_counter()-tic,peak=torch.cuda.max_memory_allocated()/2**20,
             commit=commit())
        print('reverse ready',i,len(held),flush=True)

def run(i,check):
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    key=source()
    fit,held=partition(i)
    g=design()[0]
    events=data(fit)
    bank=torch.as_tensor(events[fit].reshape(-1,1024),device='cuda').half().T
    assert bank.shape[1]==len(fit)*5
    t=np.load(DOC)['passage']
    assert t.shape==(50000,144)
    raw=torch.tensor(vectors('passage',50000),device='cuda')
    test_loss()
    net=setup()
    with torch.no_grad():
        ix=g[fit[:5]]
        baseline=embed(net,batch(t,ix),False)
        cos=F.cosine_similarity(baseline,raw[ix])
        assert cos.min()>.99995
        print('seller frozen replay',float(cos.min()),flush=True)
    sec=train(i,net,t,raw,bank,g[fit],key,check)
    encode(i,net,t,raw,bank,fit,held,events,key,sec,check)

if __name__=='__main__':
    with FileLock(str(ROOTX/'runner.lock'),timeout=1500),threadpool_limits(2):
        run(int(sys.argv[1]),'--verify' in sys.argv)

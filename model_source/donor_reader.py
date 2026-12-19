"""One donor-only pass through the joint buyer sequence, against the whole catalog."""
from pathlib import Path
import sys,time,hashlib
import numpy as np
import torch
from torch.nn import functional as F
import e5_v1_index as v1
from late_reader import Residual,trainable
from identity_control import verified,vectors
from background_metric import (ROOT,ROOTX,FileLock,pause,sha,design,save,commit,
    menus,signature,CAT,threadpool_limits,banks,META)

PACK=v1.OUT/'fit_inputs.npz'
OUT=ROOT/'donor_reader'
LAYERS=[0,3,6,9,12,15,18,21,23]
SEED=304109
def stamp():
    return [sha(Path(z)) for z in (__file__,'late_reader.py','e5_v1_index.py',PACK)]+signature()
def data():
    g,f,tr,b,h=design()
    donors=np.where(f==0)[0]
    q,p,s,ok,items,_,view=menus()
    assert len(np.unique(g))==len(g)==15999 and (f[15199:]==4).all()
    assert max(q.max(),donors.max())<15199
    assert len(donors)==3840 and np.array_equal(np.sort(q),tr[b[tr]!=0])
    assert not np.intersect1d(g[donors],g[q]).size and not np.isin(p[ok],g[donors]).any()
    table,proof=banks()
    assert np.load(META)['bank'].tolist()==proof and not table[view,0,h[q],g[q]].any()
    t=np.load(PACK)['fit']
    assert t.shape==(15199,308) and ((t==102).sum(1)==5).all()
    assert np.array_equal(t>0,np.arange(308)[None]<(t>0).sum(1)[:,None])
    return g,donors,q,t
def isolate(ids,block):
    valid=ids.ne(0)
    keep=valid[:,None,None,:]
    if block:
        last=ids.eq(102).long()
        group=last.cumsum(1)-last+1
        group[:,:3]=0
        allowed=(group[:,:,None]==group[:,None,:])|group[:,None,:].eq(0)
        keep=keep&allowed[:,None]
    return valid,(~keep).half()*torch.finfo(torch.float16).min
def embed(net,ids,block):
    live,bias=isolate(ids,block)
    x=net.embeddings(input_ids=ids)
    for layer in net.encoder.layer:x=layer(x,attention_mask=bias)[0]
    return F.normalize((x.float()*live.unsqueeze(2)).sum(1))
def setup():
    torch.manual_seed(SEED)
    net=v1.model(v1.verify())
    for i in LAYERS:
        a=net.encoder.layer[i].attention.self
        a.query=Residual(a.query)
        a.value=Residual(a.value)
    assert sum(p.numel() for p in trainable(net).values())==len(LAYERS)*65536
    return net.eval()
def load(net,state):
    params=trainable(net)
    assert params.keys()==state.keys()
    with torch.no_grad():
        for k,w in state.items():params[k].copy_(w)
def batch(t,ix):
    n=int(np.count_nonzero(t[ix],1).max())
    return torch.as_tensor(t[ix,:((n+7)//8)*8],device='cuda',dtype=torch.long)
def checkpoint(path,**obj):
    tmp=path.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(path)
@torch.no_grad()
def sanity(net,t,base,ix):
    x=batch(t,ix)
    u=embed(net,x,False)
    sim=F.cosine_similarity(u,base[ix])
    assert sim.min()>.99995,float(sim.min())
    _,m=isolate(x,True)
    assert (m[:,:,0,3:]<0).all() and (m[:,:,3,:3]==0).all()
    end=(x[0]==102).nonzero().flatten()
    assert (m[0,0,3,end[0]+1:]<0).all() and m[0,0,end[0]+1,3]<0
    print('frozen replay min cosine',round(float(sim.min()),7),flush=True)
def run(tag,test):
    assert tag in ('open','blocked')
    block=tag=='blocked'
    tic=time.perf_counter()
    OUT.mkdir(exist_ok=True)
    ck=OUT/(tag+'.pt')
    path=OUT/(tag+'.npz')
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    receipt=verified()
    g,d,q,t=data()
    base=torch.as_tensor(vectors('fit',len(t)),device='cuda',dtype=torch.float)
    center=base[d].mean(0)
    sig=stamp()+[receipt,hashlib.sha256(base[d].cpu().numpy().tobytes()).hexdigest()]
    if path.exists():
        obj=np.load(path)
        assert obj['sig'].tolist()==sig and str(obj['checkpoint'])==sha(ck)
        assert np.array_equal(obj['q'],q)
        if not test:return
    else:assert not test
    cat=F.normalize(torch.as_tensor(np.load(CAT),device='cuda').float().mean(1)).half()
    assert cat.shape==(50000,1024)
    net=setup()
    sanity(net,t,base,d[:3])
    params=trainable(net)
    opt=torch.optim.AdamW(params.values(),lr=.0002,weight_decay=.01,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.)
    stream=np.random.default_rng(SEED).permutation(d).reshape(-1,12)
    start=0
    elapsed=0.
    if ck.exists():
        z=torch.load(ck,map_location='cpu',weights_only=True)
        assert z['sig']==sig and z['tag']==tag
        start=z['done']
        elapsed=z['seconds']
        load(net,z['state'])
        opt.load_state_dict(z['opt'])
        scaler.load_state_dict(z['amp'])
        del z
    if test:assert start==len(stream)
    print(tag,'steps',start,len(stream),'loaded',round(time.perf_counter()-tic,1),flush=True)
    tic=time.perf_counter()
    metrics=[]
    for step in range(start,len(stream)):
        if step%20==0:pause()
        opt.zero_grad(set_to_none=True)
        ix=stream[step]
        ix=ix[np.argsort(np.count_nonzero(t[ix],1))]
        for sub in ix.reshape(4,3):
            vec=F.normalize(embed(net,batch(t,sub),block)-center)
            y=torch.as_tensor(g[sub],device='cuda',dtype=torch.long)
            scores=32.*(vec.half()@cat.T).float()
            loss=F.cross_entropy(scores,y)
            scaler.scale(loss*.25).backward()
            metrics.append(torch.stack([loss.detach(),(scores.argmax(1)==y).float().mean()]))
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
        if step==0:
            assert all(z.grad is not None for z in params.values())
            assert all(z.grad.norm()>0 for k,z in params.items() if k.endswith('.b.weight'))
        scaler.step(opt)
        scaler.update()
        assert scaler.get_scale()>=.125
        if (step+1)%20==0 or step==0:
            val=torch.stack(metrics).mean(0).cpu().numpy()
            metrics.clear()
            assert np.isfinite(val).all()
            seconds=elapsed+time.perf_counter()-tic
            checkpoint(ck,done=step+1,seconds=seconds,tag=tag,sig=sig,state=params,
                       opt=opt.state_dict(),amp=scaler.state_dict(),commit=commit())
            print(tag,step+1,'CE/R1',val.round(4),'s',round(seconds,1),'peak MiB',
                  round(torch.cuda.max_memory_allocated()/2**20),'grad',round(float(norm),3),flush=True)
    train_s=elapsed+time.perf_counter()-tic
    tic=time.perf_counter()
    perm=np.argsort(np.count_nonzero(t[q],1),kind='stable')
    if test:perm=perm[::60]
    result=np.empty((len(q),1024),np.float32)
    with torch.inference_mode():
        for j in range(0,len(perm),6):
            if j%480==0:
                pause()
                print(tag,'infer',j,'of',len(perm),round(time.perf_counter()-tic,2),flush=True)
            sel=perm[j:j+6]
            result[sel]=embed(net,batch(t,q[sel]),block).cpu().numpy()
    assert np.max(abs(np.linalg.norm(result[perm],axis=1)-1))<.0001
    if test:
        cos=F.cosine_similarity(torch.tensor(result[perm]),torch.tensor(obj['u'][perm]))
        assert cos.min()>.99995
        print(tag,'verified',len(perm),float(cos.min()),flush=True)
    else:
        save(path,u=result,q=q,sig=sig,checkpoint=sha(ck),train_s=train_s,
             seconds=time.perf_counter()-tic,commit=commit(),peak=torch.cuda.max_memory_allocated()/2**20)
        print(tag,'ready',round(train_s,1),round(time.perf_counter()-tic,1),flush=True)
if __name__=='__main__':
    with FileLock(str(ROOTX/'runner.lock'),timeout=1800),threadpool_limits(2):
        run(sys.argv[1],'--verify' in sys.argv)

"""Continue the second seller checkpoint in real sibling batches. All training is local."""
import time,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from leaf384_data import P,TOK,guard,proof,parent,source,vectors,ROOT,ROOTX,sha,commit,save,pause,FileLock,threadpool_limits
from donor_reader import setup,load,embed,batch,checkpoint,trainable

CK=ROOT/'leaf384_model.pt'
def key():return [sha(P),sha(Path(__file__)),sha(parent(2))]
def objective(vec,events):
    count=len(vec)
    logits=16.*(events.flatten(0,1)@vec.T)
    target=torch.arange(count,device=vec.device).repeat_interleave(5)
    return F.cross_entropy(logits,target,reduction='none').reshape(-1,5).mean(1)

def run():
    torch.set_num_threads(2)
    z=np.load(P)
    assert z['proof'].tolist()==proof()
    sig=key()
    ck=torch.load(parent(2),map_location='cpu',weights_only=True)
    assert ck['panel']==2 and ck['done']==600 and ck['sig']==source()
    net=setup()
    load(net,ck['state'])
    params=trainable(net)
    opt=torch.optim.AdamW(params.values(),lr=.000065,weight_decay=.01,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=64.)
    t=np.load(TOK)['tokens']
    cut=z['cuts'];n=len(cut)-1
    ids=z['targets'];c=z['classes']
    assert len(np.unique(ids))==len(ids) and len(ids)==cut[-1]
    assert all(np.unique(c[a:b]).size==1 and 4<=b-a<=6 for a,b in zip(cut,cut[1:]))
    real,second,mask=[torch.as_tensor(z[k],device='cuda') for k in ('gold','pseudo','used')]
    center=torch.tensor(vectors('passage',50000),device='cuda').mean(0)
    first=0;elapsed=0.
    if CK.exists():
        old=torch.load(CK,weights_only=True,map_location='cpu')
        assert old['sig']==sig
        load(net,old['state']);opt.load_state_dict(old['opt']);scaler.load_state_dict(old['amp'])
        first=old['done'];elapsed=old['elapsed']
    tic=time.perf_counter()
    for i in range(first,n):
        if i%8==0:guard();pause()
        rows=slice(cut[i],cut[i+1])
        opt.zero_grad(set_to_none=True)
        out=F.normalize(embed(net,batch(t,ids[rows]),False)-center)
        g=objective(out,real[rows])
        p=objective(out,second[rows])
        weight=mask[rows].float()
        loss=(g.sum()+(p*weight).sum())/(len(g)+weight.sum())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
        assert torch.isfinite(norm)
        scaler.step(opt);scaler.update()
        if (i+1)%32==0 or i==n-1:
            dur=elapsed+time.perf_counter()-tic
            checkpoint(CK,sig=sig,done=i+1,state=params,opt=opt.state_dict(),amp=scaler.state_dict(),
                       elapsed=dur,commit=commit(),peak=torch.cuda.max_memory_allocated()/2**20)
            print('leaf',i+1,n,round(dur,1),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    print('leaf trained',n,flush=True)

if __name__=='__main__':
    with FileLock(str(ROOTX/'runner.lock'),timeout=90),threadpool_limits(2):run()

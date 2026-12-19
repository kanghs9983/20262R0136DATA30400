"""Give each inner list a neural reader that has not seen its product.

Outer i cannot train or supply donor data. For inner j, the two mirrored
partitions share the same upstream exclusion (i,j). Train on the opposite
partition only, including neither the requested products nor their references.
These readers are training instruments, never deployed to the outer fold.
"""
import subprocess,time
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from witness_tensor import ROOT,design,save,sha,verified,threadpool_limits
from sibling_fit import start,setup,training,check,FixedEffect
from scope_fit import BATCH,SEED,tensors,schedule,predict
from bridge_nested import folder
from nest_panels import ROOT as NEST
from strong_bank import VIEWS
from setwise_train import pace

def path(i,u):return ROOT/f'mirror_{i}_{u}.npz'

def validate(i,u,block):
    g,f,tr,b,h=design()
    q=block[0]
    assert u//2!=i
    train=q[h[q]==(u^1)]
    ev=q[h[q]==u]
    assert np.array_equal(*np.split(train,2)) and np.array_equal(*np.split(ev,2))
    assert not np.intersect1d(g[ev],np.r_[g[train],g[tr[b[tr]==i]]]).size
    for v in VIEWS:
        for used,hold in [(u^1,ev),(u,train)]:
            bank=np.load(folder(i)/f'{v}{used}.npz')['bank']
            assert not np.isin(g[bank],g[hold]).any() and not (b[bank]==i).any()
    return train,ev

def fit(data,i,u,block):
    train,ev=validate(i,u,block)
    dst=path(i,u)
    source=sha(NEST/f'outer{i}_learn{u//2}.npz')
    cp=dst.with_suffix('.pt')
    if dst.exists():
        z=np.load(dst)
        assert z['model']==sha(cp) and z['source']==source
        assert np.array_equal(z['train'],train) and np.array_equal(z['q'],ev)
        return
    g,f,tr,b,h=design()
    part=h[block[0]]
    train_set,eval_set=[tuple(d[part==j] for d in block) for j in (u^1,u)]
    assert np.array_equal(train_set[0],train) and np.array_equal(eval_set[0],ev)
    for s in (train_set,eval_set):check(data,i,s)
    batches,y=schedule(*train_set[:2])
    inputs=tensors(train_set)
    torch.manual_seed(SEED+212)
    net=FixedEffect('sibling_map').cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.02,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=256)
    t=time.perf_counter()
    for order in batches:
        for a in range(0,len(order),BATCH):
            ix=torch.as_tensor(order[a:a+BATCH],device='cuda')
            opt.zero_grad(set_to_none=True)
            scores=net(data,*(v[ix] for v in inputs))
            loss=cross_entropy(scores,y[ix])
            scale.scale(loss).backward()
            scale.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            scale.step(opt);scale.update()
    seconds=time.perf_counter()-t
    t=time.perf_counter()
    out=predict(net.eval(),data,tensors(eval_set))
    elapsed=time.perf_counter()-t
    if cp.exists():
        old=torch.load(cp,map_location='cpu',weights_only=True)
        for name,x in net.state_dict().items():torch.testing.assert_close(x.cpu(),old[name])
    else:torch.save(net.state_dict(),cp)
    save(dst,q=ev,p=eval_set[1],k=eval_set[3],base=eval_set[2],score=out,train=train,
         seen=np.concatenate(batches),model=sha(cp),source=source,seconds=seconds,infer=elapsed,
         peak=torch.cuda.max_memory_allocated()/2**20,
         commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    print(i,u,len(train)//2,len(ev)//2,round(seconds,1),round(elapsed,1),flush=True)
    pace()

def run():
    verified()
    x=None
    for i in range(4):
        if all(path(i,u).exists() for u in range(8) if u//2!=i):continue
        if x is None:
            x=start()
            setup(x)
        x.outer=i
        block=training(i)[1]
        for u in range(8):
            if u//2!=i:fit(x,i,u,block)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

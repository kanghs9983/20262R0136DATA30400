"""Test one prespecified claim: supervise the complete graph including tail errors.
The short arm has identical 300-way inputs and a top-50-only likelihood.
The point arm uses the full likelihood without competitor messages.
"""
import time,subprocess
import torch
from torch.nn import functional as F
import numpy as np
from deep_records import ROOT,provenance,train_rows,prepared,reader,sha
from graph_tournament import STEPS,BATCH,Comparison,save,threadpool_limits
from setwise_train import pace

ARMS=['point','short','deep']
PRIMARY='deep'
def kind(tag):return 'mlp' if tag=='point' else 'graph_mlp'
def meta(i):return ROOT/f'fit{i}.npz'
def model(i,tag):return ROOT/f'{tag}{i}.pt'
def commit():return subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()

def checked(i):
    a=np.load(meta(i))
    assert a['tags'].tolist()==ARMS and a['inputs'].tolist()==provenance(i)
    assert a['weights'].tolist()==[sha(model(i,tag)) for tag in ARMS]
    return a

def fit(i,tag,x,y,front,mu,std,*,factory=Comparison,destination=None):
    torch.manual_seed(304087)
    net=factory(mu,std).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.04,fused=True)
    mask=x[1]
    if tag=='short':
        mask=mask&front
        y=torch.where(mask.gather(1,y[:,None]).flatten(),y,-1)
    hist=[]
    for epoch in range(STEPS):
        total=torch.zeros((),device='cuda')
        for idx in torch.randperm(len(y),device='cuda').split(BATCH):
            opt.zero_grad(set_to_none=True)
            z=net(*(v[idx] for v in x),kind(tag))
            loss=F.cross_entropy(z.masked_fill(~mask[idx],-1.e5),y[idx],
                                 ignore_index=-1,reduction='sum')
            (loss/(y[idx]>=0).sum().clamp_min(1)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            total+=loss.detach()
        hist.append(float(total/(y>=0).sum()))
        if (epoch+1)%3==0:pace()
    path=model(i,tag) if destination is None else destination
    if path.exists():
        old=torch.load(path,map_location='cpu',weights_only=True)
        for name,t in net.state_dict().items():
            torch.testing.assert_close(t.cpu(),old[name],atol=.0002,rtol=.001)
    else:torch.save(net.state_dict(),path)
    return hist

def train(rd,i):
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    q,p,k,s,target=train_rows(i)
    top=np.argsort(-s,axis=1,kind='stable')[:,:50]
    front=np.zeros_like(k)
    np.put_along_axis(front,top,True,axis=1)
    head=front[np.arange(len(q)),target]
    y=torch.as_tensor(target,device='cuda',dtype=torch.long)
    x=prepared(rd,q,p,k,s)
    front=torch.as_tensor(front,device='cuda')
    v=x[2][x[1]]
    mu,std=v.mean((0,1)),v.std((0,1)).clamp_min(.0001)
    del v
    torch.cuda.synchronize()
    setup=time.perf_counter()-start
    print('fold',i,'natural',len(q),'outside head',int((~head).sum()),'prep',round(setup,1),flush=True)
    seconds=[];loss=[]
    for tag in ARMS:
        t=time.perf_counter()
        loss.append(fit(i,tag,x,y,front,mu,std))
        seconds.append(time.perf_counter()-t)
        print(i,tag,round(seconds[-1],1),'NLL',np.round(loss[-1][::8],4),flush=True)
    save(meta(i),tags=ARMS,weights=[sha(model(i,t)) for t in ARMS],train=q,
         inputs=provenance(i),target=target,head=head,setup=setup,seconds=seconds,
         loss=loss,commit=commit(),peak=torch.cuda.max_memory_allocated()/2**20)

def run():
    rd=None
    for i in range(4):
        if not meta(i).exists():
            if rd is None:rd=reader()
            train(rd,i)
            torch.cuda.empty_cache()
        checked(i)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

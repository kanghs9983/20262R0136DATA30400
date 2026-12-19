"""Train one product-disjoint reader end-to-end without the small calibration teacher.
The graph sees 300 entrants before sampling. Conditional likelihood sampling
only reduces the costly text reader's training workload, never its test universe.
"""
import time,subprocess
import numpy as np
import torch
import torch.nn.functional as F
from wide_training import (training,sample,FRONT,DRAW,SEED,schedule,tensors,path,
                           start,setup,check,FixedEffect,sha,save,pace,threadpool_limits,design)
from deep_records import reader,CACHE,ADDED
from graph_tournament import take,Comparison
from bridge_embed import R

ROOT=R/'coupled_graph'
ROOT.mkdir(exist_ok=True)
def state(i):return ROOT/f'coupled{i}.npz'
def sources(i):
    return [sha(a) for a in [CACHE,ADDED,*[path(i,j) for j in range(4) if j!=i]]]

def commit():return subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
def checked(i):
    a=np.load(state(i))
    assert a['model']==sha(state(i).with_suffix('.pt')) and a['inputs'].tolist()==sources(i)
    return a

@torch.no_grad()
def pack(rd,q,p,s,k):
    # Keep the unlabelled graph on the host. Build it before the training sample.
    parts=[]
    count=0
    tot=tot2=0.
    for j in range(0,len(q),32):
        sl=slice(j,j+32)
        data=take(rd.panel(q[sl],p[sl],k[sl],s[sl]),'graph_mlp')
        v=data[2][data[1]]
        tot=tot+v.sum((0,1),dtype=torch.float64)
        tot2=tot2+v.square().sum((0,1),dtype=torch.float64)
        count+=v.shape[0]*v.shape[1]
        parts.append(tuple(a.cpu() for a in data))
    mu=tot/count
    std=((tot2-tot*mu)/(count-1)).clamp_min(1.e-8).sqrt()
    return tuple(torch.cat(u) for u in zip(*parts)),mu.float(),std.float()

def redistribute(z,d,ref):
    # Preserve probability of the cold role in the sampled likelihood.
    # There is no change to the already-corrected proposal log density.
    def mass(t):return t.masked_fill(ref,-1.e5).logsumexp(1,keepdim=True)
    return torch.where(ref,z,z+d+mass(z)-mass(z+d))

def validate():
    gen=torch.Generator().manual_seed(304208)
    z,d=[torch.randn(7,64,generator=gen) for _ in range(2)]
    k=torch.rand(7,64,generator=gen)>.5
    k[0]=True;k[1]=False
    z.requires_grad_(True);d.requires_grad_(True)
    u=redistribute(z,d,k)
    torch.testing.assert_close(u.logsumexp(1),z.logsumexp(1))
    assert torch.equal(u[k],z[k])
    u.sum().backward()
    assert d.grad.isfinite().all() and z.grad.isfinite().all()
    torch.testing.assert_close(redistribute(z,torch.zeros_like(z),k),z)

def train(i,x,rd,experiment=None):
    starttime=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    g,_,tr,b,_=design()
    x.outer=i
    full=training(i)
    check(x,i,full)
    assert not np.intersect1d(g[full[0]],g[tr[b[tr]==i]]).size
    graph,mu,std=pack(rd,*full)
    if experiment is not None:
        graph=graph+(experiment.intervals(i,*full[:2]),)
    loc,block=sample(*full)
    q,p,s,k=block
    batches,y=schedule(q,p)
    inp=tensors(block)
    loc=torch.as_tensor(loc,device='cuda',dtype=torch.long)
    logprob=torch.zeros(FRONT+DRAW,device='cuda')
    logprob[FRONT:]=np.log(250/DRAW)
    torch.manual_seed(SEED+212)
    trunk=FixedEffect('sibling_map').cuda()
    net=(Comparison if experiment is None else experiment.Network)(mu,std).cuda()
    params=[*trunk.parameters(),*net.parameters()]
    opt=torch.optim.AdamW(params,lr=.0025,weight_decay=.02,fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=256)
    prep=time.perf_counter()-starttime
    history=[]
    t=time.perf_counter()
    for batch in batches:
        total=torch.zeros(2,device='cuda')
        for j in range(0,len(batch),24):
            ix=batch[j:j+24]
            sl=torch.as_tensor(ix,device='cuda')
            opt.zero_grad(set_to_none=True)
            z=trunk(x,*(v[sl] for v in inp))+logprob
            a=tuple(v[ix].cuda() for v in graph)
            losses=[]
            for tag in ('mlp','graph_mlp'):
                change=(net(*a,tag)-a[0]).gather(1,loc[sl])
                scores=redistribute(z,change,inp[3][sl])
                losses.append(F.cross_entropy(scores,y[sl]))
            loss=torch.stack(losses)
            # One set of shared parameters. Prevent the point and graph
            # branches from being evaluated with independently tuned weights.
            scaler.scale(loss.mean()).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params,2.)
            scaler.step(opt)
            scaler.update()
            total+=loss.detach()*len(sl)
        history.append((total/len(batch)).tolist())
        assert np.isfinite(history[-1]).all()
        print(i,len(history),'fit',len(batch),'nll',np.round(history[-1],4),flush=True)
        pace()
    dst=state(i) if experiment is None else experiment.state(i)
    cp=dst.with_suffix('.pt')
    weights={'reader':trunk.state_dict(),'graph':net.state_dict()}
    if cp.exists():
        old=torch.load(cp,map_location='cpu',weights_only=True)
        for tag,model in weights.items():
            for name,v in model.items():
                torch.testing.assert_close(v.cpu(),old[tag][name],rtol=.001,atol=.0002)
    else:torch.save(weights,cp)
    sec=time.perf_counter()-t
    save(dst,train=q,sel=np.concatenate(batches),
         inputs=sources(i) if experiment is None else experiment.sources(i),model=sha(cp),
         prep=prep,seconds=sec,peak=torch.cuda.max_memory_allocated()/2**20,history=history,commit=commit())
    print('fold',i,'prep / train',round(prep,1),round(sec,1),flush=True)

def run():
    validate()
    x=None
    for i in range(4):
        if not state(i).exists():
            if x is None:
                rd=reader()
                x=start()
                setup(x)
            train(i,x,rd)
            torch.cuda.empty_cache()
        checked(i)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

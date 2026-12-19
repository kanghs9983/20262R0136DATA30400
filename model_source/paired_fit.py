"""Train one single-list reader from paired, product-disjoint trajectories.
The companion list and matching are training-time information only."""
import sys,time,subprocess
import numpy as np
import torch
from torch.nn import functional as F
from paired_review import ROOT,EXTRA,inputs,paired,dest
from paired_mirrors import parts,pace
from graph_tournament import (ReviewGraph,FILE,CAT,LOCK as PREV,sha,save,D,
    design,collect,ROUTES,preserve,predict,Comparison,threadpool_limits,
    take,outcome,STEPS,BATCH)
from slate_projection import agreement,overlap

ARMS=['pooled','rank_match','identity_match']
LOCK=ROOT/'choices.npz'
class Paired(ReviewGraph):
    key='paired_graph'
    primary='identity_match'
    command='python paired_mirrors.py && python paired_review.py && python paired_probe.py && python paired_fit.py'
    labels=['sibling_map','graph_mlp']+ARMS
    def __init__(self):
        super().__init__()
        x=np.load(EXTRA)
        assert x['proof'].tolist()==inputs()
        joint=np.r_[self.keys,x['keys']]
        ix=np.argsort(joint)
        self.keys=joint[ix]
        self.x=np.concatenate([self.x,x['x']])[ix]
        assert (np.diff(self.keys)>0).all()
    def proof(self):
        return [sha(PREV),sha(EXTRA),sha(FILE)]+[sha(dest(*a)) for a in parts()]+[
            sha(ROOT/f'{arm}_{i}.pt') for i in range(4) for arm in ARMS]
    def seconds(self):
        return float(np.load(EXTRA)['seconds'])+sum(float(np.load(dest(*a))['seconds']) for a in parts())
    def peak(self):return float(np.load(LOCK)['peak'])

def panel(reader,q,views,g):
    labels=np.stack([(p==g[q,None])&~k for p,k,s in views])
    seen=labels.any(2)
    use=seen.any(0)
    assert np.unique(g[q[use]]).size==use.sum()
    p,k,s=[np.concatenate([v[use] for v in col]) for col in zip(*views)]
    both=take(reader.panel(np.tile(q[use],2),p,k,s),'graph_mlp')
    z,active=both[:2]
    device=z.device
    truth=torch.tensor(labels[:,use].argmax(2),device=device,dtype=torch.long)
    valid=torch.tensor(seen[:,use],device=device)
    matched=overlap(*torch.as_tensor(p,device=device).chunk(2),*active.chunk(2),*z.chunk(2))
    # Check the identity join, without using labels to nominate an edge.
    left,mate,slots=matched
    pos=valid.all(0)
    assert torch.equal(mate[pos,truth[0,pos]],truth[1,pos])
    assert left[pos,truth[0,pos]].all()
    return both,truth,valid,matched

def train(i,arm,pack,paired_loss=None,directory=ROOT):
    torch.manual_seed(304087)
    both,y,valid,meta=pack
    sz=y.size(1)
    values=both[2][both[1]]
    net=Comparison(values.mean((0,1)),values.std((0,1)).clamp_min(.0001)).cuda()
    del values
    cp=directory/f'{arm}_{i}.pt'
    if cp.exists():
        net.load_state_dict(torch.load(cp,weights_only=True,map_location='cpu'))
        return net.eval()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.04,fused=True)
    for _ in range(STEPS):
        for ix in torch.randperm(sz,device='cuda').split(BATCH):
            opt.zero_grad(set_to_none=True)
            ids=torch.cat([ix,ix+sz])
            raw=net(*(u[ids] for u in both),'graph_mlp')
            mask=valid[:,ix]
            z=raw.masked_fill(~both[1][ids],-1.e5)
            losses=F.cross_entropy(z,y[:,ix].reshape(-1),reduction='none').reshape(2,-1)
            risk=(losses*mask).sum(0)/mask.sum(0)
            if paired_loss is not None:
                prior=both[0][ids].masked_fill(~both[1][ids],-1.e5)
                before=F.cross_entropy(prior,y[:,ix].reshape(-1),reduction='none').reshape(2,-1)
                risk=paired_loss(losses,before,mask,arm)
            elif arm!='pooled':
                penalty=agreement(*raw.chunk(2),*(u[ix] for u in meta),arm=='rank_match')
                risk=risk+penalty*mask.all(0)
            risk.mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
    torch.cuda.synchronize()
    tmp=cp.with_suffix('.partial')
    torch.save(net.state_dict(),tmp)
    tmp.rename(cp)
    return net.eval()

def run(reader,arms=ARMS,old=PREV,dst=LOCK,inherit=(0,-1),source=ReviewGraph,paired_loss=None):
    if dst.exists():return
    base=np.load(old)
    assert base['hashes'].tolist()==source.proof(reader)
    reader.catalog=torch.from_numpy(np.load(CAT)).cuda()
    g,f,tr,b,h=design()
    data=[collect('sibling_map',tag)[:2] for tag in ROUTES]
    q=base['q']
    shape=(2,len(reader.labels),len(q),50)
    logits=np.full(shape,np.nan,'f')
    order=np.full(shape,-1,'i2')
    assert reader.labels==[str(base['labels'][j]) for j in inherit]+arms
    for x,key in [(order,'orders'),(logits,'logits')]:x[:,:len(inherit)]=base[key][:,list(inherit)]
    times=[];sources=[];extra=[]
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    for i in range(4):
        row,views,proof,mirror=paired(i)
        sources.extend(proof);extra.extend(mirror)
        ev=b[q]==i
        assert not np.intersect1d(g[row],g[q[ev]]).size
        t=time.perf_counter()
        pack=panel(reader,row,views,g)
        nets={}
        for arm in arms:
            nets[arm]=train(i,arm,pack,paired_loss,dst.parent)
            pace()
        elapsed=time.perf_counter()-t
        print('fold',i,'fit samples / common / sec',pack[1].size(1),int(pack[2].all(0).sum()),round(elapsed,1),flush=True)
        del pack
        t=time.perf_counter()
        for j,((who,items,role,_),score) in enumerate(data):
            assert np.array_equal(q,who)
            k,s=role[ev],score[ev]
            test=reader.panel(q[ev],items[ev,:50],k,s)
            for l,arm in enumerate(arms,len(inherit)):
                logits[j,l,ev]=predict(nets[arm],test,'graph_mlp')
                order[j,l,ev]=preserve(s,k,logits[j,l,ev])
            del test
        times.append((elapsed,time.perf_counter()-t))
    assert np.isfinite(logits).all() and (order>=0).all()
    assert sources==base['sources'].tolist() and extra==[sha(dest(*a)) for a in parts()]
    save(dst,q=q,labels=reader.labels,orders=order,logits=logits,times=times,sources=sources,
         readers=base['readers'],hashes=reader.proof(),peak=torch.cuda.max_memory_allocated()/2**20,
         commit=commit)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        reader=Paired()
        verify='--verify' in sys.argv
        if not verify:run(reader)
        print('advance',outcome(ROOT,reader,verify)['advance'])

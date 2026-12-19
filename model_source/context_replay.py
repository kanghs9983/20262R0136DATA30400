"""Trace the actual held C48 decisions. Each candidate keeps its own evidence
but must explain itself against a consensus that cannot vote for it.
Only the query itself and its own reference panel are used at inference.
"""
import sys,time,os
if __name__=='__main__':os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
import numpy as np
from court_fit import Court,model,output,receipt
from repeat_buyer import pool,panel
from court_panel import file,D,proof
from identity_exchange import sha,design,commit,save,pause,threadpool_limits
from slate_gnn import features
from quota_intervention import A
from filelock import FileLock
from pathlib import Path
TAGS=['c21','gallery_only','before_court','market_reader','reviewers','local_graph','market_graph','no_self','no_leader']
def sig(i):return [sha(Path(__file__)),*receipt(i),sha(model(i,A)),sha(output(i,A))]
def dest(i):return D/f'context_trace_{i}.npz'
def removed(z,x,mode):
    # Batched delete-one posterior mean. Recompute the leader directly
    # to avoid dividing by nearly zero for highly confident requests.
    win=z.argmax(1,keepdim=True)
    idx=torch.arange(len(z),device=z.device)[:,None]
    self_top=z.clone().scatter_(1,win,-torch.inf)
    def avg(logit):return (logit.softmax(1)[:,:,None]*x).sum(1,keepdim=True)
    if mode=='no_leader':
        # Remove the strongest *other* option. The leader loses the runner-up.
        second=self_top.argmax(1,keepdim=True)
        return avg(self_top).expand_as(x).clone().index_put_((idx,win),avg(z.clone().scatter_(1,second,-torch.inf)))
    assert mode=='no_self'
    w=z.softmax(1)[:,:,None]
    v=(avg(z)-x*w)/(1.-w).clamp_min(.49999)
    v[idx,win]=avg(self_top)
    return v

def test():
    torch.manual_seed(911)
    x=torch.randn(9,24,7)
    z=12*torch.randn(9,24)
    for mode in TAGS[-2:]:
        ctx=removed(z,x,mode)
        for j in range(len(z)):
            for k in range(z.shape[1]):
                t=z[j].clone()
                if mode=='no_self':u=k
                else:
                    t[k]=-torch.inf
                    u=t.argmax()
                t=z[j].clone()
                t[u]=-torch.inf
                torch.testing.assert_close(ctx[j,k],t.softmax(0)@x[j])
def stages(net,data):
    x,live,seen,bid,edge,pos,s,a,e,ix,v,h=data
    base=net.market.base
    init,b=bid.unbind(2)
    mask=lambda t:t.masked_fill(~live,-1.e5)
    def offset(t):return mask(t)-mask(t).topk(10,1).values[:,-1:]
    p,q=mask(init).log_softmax(1),mask(b).log_softmax(1)
    vote=torch.stack([offset(init)/4.,offset(b)/4.,b-init,p/5.,q/5.,seen.float()],2)
    vote=torch.cat([vote.clamp(-6.,6.),torch.zeros((*b.shape,4),device=b.device)],2)
    z=base.project(((x.float()-base.mu)/base.sd).clamp(-6,6))
    m=net.market
    f=((edge.float()-m.mu[-8:])/m.sd[-8:]).clamp(-6,6)
    gx=features(e,s,a)
    def graph(arm):
        y=net.compare(s,a,gx,ix.long(),v,h,arm)
        return torch.zeros_like(b).scatter_add(1,pos.long(),(y-s).masked_fill(~a,0.))
    shift=graph('graph_mlp')
    def produce(mode):
        def center(logit,u):
            if mode=='normal':return (logit.exp()[:,:,None]*u).sum(1,keepdim=True).expand_as(u)
            return removed(logit,u,mode)
        j=mask(b+base.join(torch.cat([z,center(p,z),center(q,z),vote],2)).squeeze(-1))
        other=center(q,f.flatten(2)).reshape_as(f)
        r=m.review(torch.cat([f,f-other],3))
        audit=m.assess(torch.cat([r,r,r-r,torch.zeros_like(r[...,:1])],3))
        y=m.proof(torch.cat([audit.mean(2),audit.amax(2)],2)).squeeze(-1)
        return j,j+y.masked_fill(~live,0.)
    j,t=produce('normal')
    return [mask(init),mask(b),j,t,t+graph('mlp'),t+shift,
            *[produce(k)[1]+shift for k in TAGS[-2:]]]

@torch.inference_mode()
def build(i,universe,check):
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    signature=sig(i)
    z,raw,edges=universe
    g,_,tr,b,_=design()
    rows=np.flatnonzero(b[tr]==i)
    n=len(tr)-len(rows)
    w=torch.load(model(i,A),weights_only=True,map_location='cpu')
    assert w['source']==receipt(i)
    net=Court(w['net']['mu'].numpy(),w['net']['sd'].numpy())
    net.load_state_dict(w['net'])
    net.cuda().eval()
    grid=panel(i)
    cp=np.load(file(i))
    assert cp['proof'].tolist()==proof(i)
    seq=grid['seq'][n:]
    assert np.array_equal(seq,np.tile(rows,4))
    baseline=np.load(output(i,A))
    assert baseline['origin']==sha(model(i,A))
    stored=baseline['s']
    out=[]
    err=0.
    cols=[grid[k][n:] for k in ['live','seen','bids']]
    cols.extend([cp[k][n:] for k in ['pos','s','active','edge','ix','valid','attr']])
    for start_ix in range(0,len(seq),64):
        if start_ix%2048==0:pause()
        u=slice(start_ix,start_ix+64)
        block=[t[u] for t in cols]
        data=[raw[seq[u]],*block[:3],edges[seq[u]],*block[3:]]
        values=stages(net,[torch.as_tensor(a,device='cuda') for a in data])
        val=torch.stack(values,dim=0).cpu().numpy()
        err=max(err,float(np.max(np.abs(stored[u]-val[5]))))
        assert err<1.e-4 and np.isfinite(val).all(),err
        val[5]=stored[u]
        out.append(val)
    scores=np.concatenate(out,axis=1)
    pack=dict(scores=scores,source=signature,tags=TAGS[1:],seq=seq)
    print('trace',i,len(seq),'peak error',err,flush=True)
    loc=dest(i)
    if loc.exists():
        old=np.load(loc)
        for k,v in pack.items():np.testing.assert_array_equal(v,old[k])
    else:
        assert not check
        save(loc,**pack,seconds=time.perf_counter()-start,commit=commit(),peak=torch.cuda.max_memory_allocated()/2**20)

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(2),FileLock(str(D/'trace.lock')):
        test()
        verify='--verify' in sys.argv
        u=pool()
        for i in (1,2,3):
            if dest(i).exists() and not verify:
                assert np.load(dest(i))['source'].tolist()==sig(i)
            else:build(i,u,verify)

"""Upstream intervention: route EVERY eligible new cold offer through the
actual held 300-reader before the graph. No candidate eviction, no refit.
The timeline path and its no-calendar control use their own original prices.
"""
from pathlib import Path
import sys,time
import torch
import numpy as np
from scipy.special import logsumexp
from filelock import FileLock
from graph_link import (BASE,R,N,MEMORY,SOURCE,dst,inputs,reconstruct,Link,OLD)
from wide_choice import panels,FixedEffect,check,setup,start
from frontier_market import INDEX,source,design,sha,commit,save,threadpool_limits
from repeat_panel import panel,path
from identity_exchange import ROOTX,pause

ROOT=ROOTX/'complete_read'
ROOT.mkdir(exist_ok=True)
ROUTES=['race','link']
def file(i,t):return ROOT/f'{t}_{i}.npz'
def signature(i):
    return [sha(Path(__file__)),sha(INDEX),sha(path(i)),sha(OLD/f'sampled{i}.pt'),
            sha(dst(i)),*inputs(i)]
def material(i,t):
    g,_,tr,b,h=design()
    if t=='race':
        (q,p,k,_),prices,_,_=panels()
        v=b[q]==i
        z=np.load(OLD/f'sampled{i}.npz')
        assert np.array_equal(q[v],z['ev']) and np.array_equal(p[v],z['p'])
        return q[v],p[v],k[v],prices['anchored'][v],z['scores']
    z=np.load(dst(i))
    assert z['proof'].tolist()==inputs(i)
    q,p,k=[z[a] for a in ['q','p','k']]
    a=np.load(SOURCE)
    v=b[a['q']]==i
    assert all(np.array_equal(z[x],a[x][v]) for x in ('q','p','k'))
    cp=MEMORY/f'marks{i}.pt'
    mk=np.load(cp.with_suffix('.npz'))
    assert mk['checkpoint']==sha(cp) and not np.intersect1d(g[q],g[mk['train']]).size
    key=sha(BASE/'panel.npz')
    assert a['panel']==key
    net=Link(False).cuda().eval()
    net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
    bank=np.load(R/'v332_family/local.npz')
    u=reconstruct(i,net,q,p,k,a['prior'][v],bank['digest'][:N],bank['meta'][:N],key)
    return q,p,k,u,z['logits']

def join(i,t):
    g,_,tr,b,h=design()
    q,p,k,u,old=material(i,t)
    assert np.array_equal(q,np.tile(tr[b[tr]==i],2))
    a=panel(i)
    begin=len(tr)-len(q)//2+ROUTES.index(t)*len(q)
    sl=slice(begin,begin+len(q))
    seq=a['seq'][sl]
    assert np.array_equal(tr[seq],q)
    z=np.load(INDEX)
    assert z['source'].tolist()==source()
    items=z['p'][seq]
    live=a['live'][sl];seen=a['seen'][sl]
    e=a['bids'][sl,:,0].astype('d')
    # Map primary positions to blind menu. Preserve every original reference.
    original=np.zeros_like(p,dtype='i')
    left,right=np.where(~k)
    r,c=np.where(seen)
    ids=50000*r+items[r,c]
    index=ids.argsort()
    ptr=index[np.searchsorted(ids[index],50000*left+p[left,right])]
    assert len(ptr)==len(r) and np.array_equal(r[ptr],left)
    original[left,right]=c[ptr]
    assert np.array_equal(items[left,c[ptr]],p[left,right])
    shift=logsumexp(np.where(~k,u,-np.inf).astype('d'),1)-logsumexp(np.where(seen,e,-np.inf),1)
    add=live&~seen
    # A common currency for the newly observed products. All original logits
    # remain exactly as they were at the input to the full reader.
    extra=(e+shift[:,None]).astype('f')
    return q,p,k,u,old,items,original,live,seen,add,extra

@torch.inference_mode()
def build(x,i,t,verify):
    timer=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    sig=signature(i)
    cp=OLD/f'sampled{i}.pt'
    proof=np.load(cp.with_suffix('.npz'))
    g,_,tr,b,h=design()
    assert proof['model']==sha(cp) and not np.intersect1d(g[proof['q']],g[tr[b[tr]==i]]).size
    x.outer=i
    net=FixedEffect('sibling_map').cuda().eval()
    net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
    q,p,k,u,old,items,loc,live,seen,add,extra=join(i,t)
    n=len(q)
    def infer(qq,pp,uu,kk):
        order=np.argsort(-uu,axis=1,kind='stable')
        put=lambda a:torch.as_tensor(a,device='cuda')
        z=net(x,put(qq),*[put(np.take_along_axis(v,order,1)) for v in (pp,uu,kk)])
        return np.take_along_axis(z.cpu().numpy(),order.argsort(1),1)
    err=0.
    for j in np.array_split(np.linspace(0,n-1,24,dtype=int),4):
        baseline=infer(q[j],p[j],u[j],k[j])
        assert np.allclose(baseline,old[j],atol=.012,rtol=.002)
        err=max(err,float(abs(baseline-old[j]).max()))
    print(t,'reader replay',round(err,6),'original',len(q),'extra',int(add.sum()),flush=True)
    nums=add.sum(1)
    assert nums.min()>0
    scores=np.zeros_like(extra)
    initial=np.zeros_like(extra)
    head=np.empty_like(u)
    walked=np.zeros(n,bool)
    check(x,i,(q,items,extra,~live))
    check(x,i,(q,p,u,k))
    # Bucket by exact support: no padding. The reader uses the share of
    # offers with memory, so padding would bias every product in a row.
    probe=set(np.linspace(0,n-1,16,dtype=int).tolist())
    replay=np.load(file(i,t)) if verify else None
    for j,m in enumerate(np.unique(nums)):
        group=np.flatnonzero(nums==m)
        batch=max(1,2048//(300+int(m)))
        if j%32==0:pause()
        for a in range(0,len(group),batch):
            idx=group[a:a+batch]
            if verify and not probe.intersection(idx.tolist()):continue
            extension=lambda d:d[idx][add[idx]].reshape(len(idx),m)
            pp=np.c_[p[idx],extension(items)]
            uu=np.c_[u[idx],extension(extra)]
            kk=np.c_[k[idx],np.zeros((len(idx),m),bool)]
            assert (np.diff(np.sort(pp,1),1,axis=1)>0).all()
            out=infer(q[idx],pp,uu,kk)
            if probe.intersection(idx.tolist()):
                alone=infer(q[idx[:1]],pp[:1],uu[:1],kk[:1])
                assert np.allclose(alone,out[:1],atol=.012,rtol=.002)
            r,c=np.where(~k[idx])
            head[idx]=out[:,:300]
            initial[idx[r],loc[idx][r,c]]=u[idx][r,c]
            scores[idx[r],loc[idx][r,c]]=head[idx][r,c]
            r,c=np.where(add[idx])
            initial[idx[r],c]=extra[idx[r],c]
            scores[idx[r],c]=out[:,300:].ravel()
            walked[idx]=True
        if j%50==0:print(t,'read',int(walked.sum()),flush=True)
    if verify:
        assert walked[list(probe)].all() and replay['src'].tolist()==sig
        assert np.array_equal(replay['live'],live) and np.array_equal(replay['seen'],seen)
        assert np.array_equal(replay['initial'][walked],initial[walked])
        for tag,z in [('scores',scores),('head',head)]:
            assert np.allclose(replay[tag][walked],z[walked],atol=.012,rtol=.002)
        assert np.isfinite(replay['scores']).all()
    else:
        assert walked.all() and np.isfinite(scores).all() and not scores[~live].any()
        save(file(i,t),q=q,items=items,live=live,seen=seen,initial=initial,scores=scores,
             p=p,k=k,old=old,head=head,src=sig,err=err,seconds=time.perf_counter()-timer,
             commit=commit(),peak=torch.cuda.max_memory_allocated()/2**20)
    print(t,'checked' if verify else 'locked',int(walked.sum()),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with FileLock(str(ROOTX/'runner.lock'),timeout=900),threadpool_limits(2):
        i=int(sys.argv[1])
        verify='--verify' in sys.argv
        x=start()
        setup(x)
        for t in ROUTES:
            if not file(i,t).exists():assert not verify
            else:
                assert np.load(file(i,t))['src'].tolist()==signature(i)
                if not verify:continue
            build(x,i,t,verify)
            pause()

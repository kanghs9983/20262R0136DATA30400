"""Local interference rejection from the lower slate, applied to five buyer vectors."""
from pathlib import Path
import time,sys
import numpy as np
import torch
from torch.nn.functional import normalize
from scipy.special import log_softmax
from bridge_embed import read
from graph_inputs import CAT,origin
from repeat_panel import panel,path
from study_registry import register
from open_universe import dst,META
from chance_panel import banks
from complete_read import (ROOT,ROOTX,FileLock,pause,INDEX,sha,design,save,commit,
                           threadpool_limits)
from frontier_audit import F,ci
from buyer_population import fit,order

CACHE=ROOT/'background_metric.npz'
REPORT=F/'background_metric.json'
TAGS=['original','plain','rotated','local']
def signature():return [sha(p) for p in [Path(__file__),CAT,path(0),INDEX,dst(0),META]]+origin()
def menus():
    g,_,tr,b,h=design()
    a=panel(0)
    seq=a['seq'][:int((b[tr]!=0).sum())]
    q=tr[seq]
    x=np.load(dst(0))
    assert np.array_equal(x['q'],q)
    obj=np.load(INDEX)
    assert np.array_equal(obj['q'],tr)
    p=obj['p'][seq]
    valid=a['live'][:len(q)]
    s=a['bids'][:len(q),:,1]
    assert valid.sum(1).min()>=114
    perm=np.argsort(-np.where(valid,s,-np.inf),axis=1,kind='stable')[:,:114]
    return q,p,s,valid,np.take_along_axis(p,perm,1),np.take_along_axis(s,perm[:,:50],1),x['view']

def similarity(r,d,c):
    # M = I - C.T @ inv(I + C @ C.T) @ C.
    # Only the supplied products for this request define C. No outcomes.
    probes=torch.cat([r,d],1)
    if c is None:mapped=probes
    else:
        gram=c@c.transpose(1,2)
        gram.diagonal(dim1=1,dim2=2).add_(1.)
        coeff=torch.linalg.solve(gram,c@probes.transpose(1,2))
        mapped=probes-coeff.transpose(1,2)@c
    length=(mapped*probes).sum(2).clamp_min(1.e-8).sqrt()
    cos=mapped[:,:5]@d.transpose(1,2)/(length[:,:5,None]*length[:,None,5:])
    return torch.stack([cos.mean(1),cos.amax(1),cos.amin(1)],-1)

@torch.no_grad()
def build(check):
    stamp=signature()
    if CACHE.exists() and not check:
        assert np.load(CACHE)['stamp'].tolist()==stamp
        return
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    g,f,tr,b,h=design()
    q,_,_,_,p,_,_=menus()
    assert np.all(f[q]>0) and not np.intersect1d(g[q],g[tr[b[tr]==0]]).size
    catalog=normalize(torch.from_numpy(np.load(CAT)).cuda().float(),dim=-1)
    buyers=read()[0]
    normalized=normalize(torch.from_numpy(buyers[q]-buyers[f[:len(buyers)]==0].mean((0,1))).cuda(),dim=-1)
    torch.backends.cuda.matmul.allow_tf32=False
    parts=[]
    for j in range(0,len(q),32):
        if j%1280==0:pause()
        sl=slice(j,j+32)
        m=catalog[torch.as_tensor(p[sl],device='cuda').long()]
        vals=[]
        for d in m.unbind(2):
            r=normalized[sl]
            head,tail=d[:,:50],d[:,50:]
            base=similarity(r,head,None)
            moved=similarity(r,head,tail)
            null=similarity(r,head,tail.roll(137,-1))
            if j==0:
                # Dense solve on a reduced coordinate block versus the Woodbury identity.
                a,b0,c=[v[:1,:,:96].double() for v in (r,head,tail)]
                l=torch.linalg.cholesky(torch.eye(96,device='cuda')+c.transpose(1,2)@c)
                def direct(x):
                    return normalize(torch.linalg.solve_triangular(l,x.transpose(1,2),upper=False).transpose(1,2),dim=2)
                dot=direct(a)@direct(b0).transpose(1,2)
                expected=torch.stack([dot.mean(1),dot.amax(1),dot.amin(1)],2)
                assert torch.allclose(expected,similarity(a,b0,c),atol=1.e-8,rtol=0)
                assert torch.allclose(moved[:1],similarity(r[:1],head[:1],tail[:1].flip(1)),atol=.00001)
            vals.append(torch.stack((base,null-base,moved-base),1))
        parts.append(torch.cat(vals,3).cpu().numpy())
    raw=np.concatenate(parts)
    assert np.isfinite(raw).all()
    if check:
        z=np.load(CACHE)
        assert np.array_equal(z['q'],q) and z['stamp'].tolist()==stamp
        assert np.allclose(z['raw'],raw,rtol=0,atol=.00001)
    else:
        save(CACHE,raw=raw,stamp=stamp,q=q,seconds=time.perf_counter()-start,
             peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
    print('metric frozen',raw.shape,flush=True)

def assess(check):
    timer=time.perf_counter()
    z=np.load(CACHE)
    assert z['stamp'].tolist()==signature()
    q,p,s,eligible,local,scores,v=menus()
    g,f,tr,b,h=design()
    assert np.array_equal(q,z['q']) and np.array_equal(np.sort(q),tr[b[tr]!=0])
    mask,links=banks()
    assert np.load(META)['bank'].tolist()==links
    assert not mask[v,0,h[q],g[q]].any()
    full=order(s,(p==g[q,None])&eligible,eligible)
    prior=log_softmax(scores.astype('d'),1)
    y=local[:,:50]==g[q,None]
    valid=y.any(1)
    assert np.array_equal(valid,full<=50)
    source=z['raw'].astype('d')
    source-=source.mean(2,keepdims=True)
    base,sham,real=source.transpose(1,0,2,3)
    ranks=[full]
    report=dict(seal=sha(CACHE))
    group=2*h[q]+v
    splits=[]
    for c in np.unique(group):
        ix=np.where(group==c)[0]
        for hold in np.array_split(np.random.default_rng(30104+int(c)).permutation(ix),4):
            learn=np.setdiff1d(ix,hold)
            learn=learn[valid[learn]]
            assert not np.intersect1d(g[q[learn]],g[q[hold]]).size
            assert not mask[v[hold[0]],0,h[q[hold[0]]],g[q[hold]]].any()
            splits.append((learn,hold))
    assert np.array_equal(np.sort(np.concatenate([x for _,x in splits])),np.arange(len(q)))
    for tag,x in zip(TAGS[1:],[base,np.concatenate([base,sham],2),np.concatenate([base,real],2)]):
        shift=np.full_like(prior,np.nan)
        for learn,hold in splits:
            w=fit(prior[learn],x[learn],y[learn],np.ones_like(y[learn]))
            shift[hold]=x[hold]@w
        assert np.isfinite(shift).all()
        adjusted=log_softmax(prior+shift,1)
        r=np.where(valid,order(adjusted,y,np.ones_like(y)),full)
        ranks.append(r)
        won=(r<=10)&(full>10);lost=(r>10)&(full<=10)
        delta=won.astype(int)-lost
        d=dict(net=int(delta.sum()),won=int(won.sum()),lost=int(lost.sum()),
               deep=int((won&(full>20)).sum()),early_loss=int((lost&(full<=5)).sum()),
               log_gain=round(float(((adjusted-prior)*y).sum()),5),ci=ci(delta))
        print(tag,d,flush=True)
        report[tag]=d
    x=report['local']
    report['advance']=x['net']>=15 and x['deep']>0 and all(
        x[t]>max(0,report['plain'][t],report['rotated'][t]) for t in ['net','log_gain'])
    print('advance',report['advance'])
    register(out=REPORT,key='local_background_',scope='training_mirrors',tags=TAGS,q=q,
        ranks=np.stack(ranks),width=600,notes=report,command='python background_metric.py',
        compute=time.perf_counter()-timer+float(z['seconds']),peak=float(z['peak']),check=check)

if __name__=='__main__':
    torch.set_num_threads(2)
    check='--verify' in sys.argv
    with threadpool_limits(2),FileLock(str(ROOTX/'runner.lock'),timeout=1800):
        build(check)
        assess(check)

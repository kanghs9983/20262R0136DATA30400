"""Score double-excluded decoder training slates from triple-excluded retrieval."""
import time,sys
import numpy as np
import torch
from nest_panels import ROOT,folder,bank,parts,sha,save,design,K,threadpool_limits
from strong_panel import array,estimate
from bridge_mine import fields,context,W
from bridge_fit import VIEWS
from local_history import SLOTS

def wait(path):
    for _ in range(300):
        if path.exists():return
        time.sleep(3)
    raise TimeoutError(path.name)

def marks(view,q,ref,meta):
    # First nine mark coordinates of link_trial.batch. No text identifier comparisons.
    l,r=SLOTS[view]
    assert not set(l)&set(r)
    i,j=np.where(ref>=0)
    m=torch.as_tensor(meta[q[i]][:,l,None],dtype=torch.float32)
    n=torch.as_tensor(meta[ref[i,j]][:,None,r],dtype=torch.float32)
    dt,stars,votes,cert=(m-n).abs().unbind(3)
    age=dt.clamp_min(1)
    gap=(torch.log1p(dt)-5)/2
    ordering=(m[...,0]-n[...,0]).sign()*(m[...,2]-n[...,2])
    activity=(m[...,2]>0)^(n[...,2]>0)
    v=torch.stack([gap,stars/4,votes/2,cert,ordering/2,activity.float(),
                   gap*activity,torch.exp(-age/30),torch.exp(-age/365)],3)
    dst=np.zeros((*ref.shape,2,3,9),'f2')
    dst[i,j]=v.half().numpy()
    return dst

def transform(r,ctx):
    g,f,tr,b,h=design()
    folder0=folder(r)
    path=folder0/'calibration.npz'
    if not path.exists():
        params=np.full((8,20),np.nan)
        for j in parts(r):
            for view in VIEWS:wait(folder0/f'full_{view}{j}.npz')
            fit=[array(v,j,folder0) for v in VIEWS]
            params[j]=estimate(*[np.concatenate(a) for a in zip(*fit)],g)
        save(path,w=params)
    key=sha(path)
    w=np.load(path)['w']
    fit=np.load(folder0/'fit.npz')
    assert (b[fit['train']]==r).all()
    if ctx is None:ctx=context()
    for view in VIEWS:
        for j,expected,ref in bank(r,view):
            dst=folder0/f'train{view}{j}.npz'
            if dst.exists():
                assert np.load(dst)['panel']==key
                continue
            t=time.perf_counter()
            q,p,k,ok,cold,x=array(view,j,folder0)
            assert np.array_equal(expected,q)
            assert np.array_equal(ref,np.load(folder0/f'{view}{j}.npz')['bank'])
            assert not np.isin(h[ref],[j^1,8,9]).any()
            assert not np.isin(g[fit['train']],g[q]).any()
            s=cold+x@w[j^1]
            s[~ok]=-1.e6
            order=np.argsort(-s,1,kind='stable')[:,:K]
            get=lambda a:np.take_along_axis(a,order,1)
            assert get(ok).all() and (np.diff(np.sort(get(p),1),1)>0).all()
            raw=np.load(folder0/f'full_{view}{j}.npz')['raw']
            aligned=raw[np.arange(len(q))[:,None],order[:,:W]]
            index=np.full(50000,-1,'i')
            index[g[ref]]=ref
            rr=index[get(p)[:,:W]]
            assert np.array_equal(rr>=0,get(k)[:,:W])
            rv,edge=fields(q,get(p)[:,:W],rr,view,*ctx)
            mk=marks(view,q,rr,ctx[2])
            save(dst,q=q,p=get(p),s=get(s).astype('f'),k=get(k),cold=get(cold)[:,:W],
                 raw=aligned,review=rv,edge=edge,marks=mk,panel=key,seconds=time.perf_counter()-t)
        print('done',r,view,flush=True)
    return ctx

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        ctx=None
        for r in map(int,sys.argv[1:]):ctx=transform(r,ctx)

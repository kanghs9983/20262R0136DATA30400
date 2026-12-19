"""Build the inner training slates, then score the untouched outer group.
Output order and masks match the ordinary reconstruction exactly."""
import time
import numpy as np
import torch
import lightgbm as lgb
from torch.nn.functional import normalize
from bridge_embed import read,R,N
from bridge_nested import folder,stem,parts,OUT,inner
from bridge_fit import BASE,design,sha,save,VIEWS,threadpool_limits,load,ARMS,W,DEVICE,SEED,Evidence,risk,forward,infer
from bridge_fields import fields,vectors,verified
from strong_panel import more,array,estimate
from strong_bank import M,K

def judges(i):
    g,f,tr,b,h=design()
    val=np.full((M,K),np.nan,'f')
    models=[None]*4
    for j in range(4):
        if i==j:continue
        path=stem(i,j)
        w=path.with_suffix('.txt')
        z=np.load(path.with_suffix('.npz'))
        assert sha(w)==z['digest'] and not np.isin(b[z['train']],[i,j]).any()
        assert np.array_equal(z['hold'],tr[np.isin(b[tr],[i,j])])
        use=b[z['hold']]==j
        val[z['hold'][use]]=z['score'][use]
        models[j]=lgb.Booster(model_file=str(w))
    assert np.array_equal(np.isfinite(val).all(1),np.isin(h,parts(i)))
    return models,val

def panel(i):
    dest=folder(i)
    g,f,tr,b,h=design()
    valid=parts(i)
    more(dest,valid,judges(i))
    path=dest/'calibration.npz'
    if not path.exists():
        params=np.full((8,20),np.nan)
        for j in valid:
            fit=[array(v,j,dest) for v in VIEWS]
            params[j]=estimate(*[np.concatenate(a) for a in zip(*fit)],g)
        save(path,w=params)
    return np.load(path)['w'],sha(path)

def materialize(i,ctx):
    dest=folder(i)
    g,f,tr,b,h=design()
    w,key=panel(i)
    for v in VIEWS:
        for j,expected,bank in inner(i,v):
            path=dest/f'train{v}{j}.npz'
            if path.exists():
                assert np.load(path)['panel']==key
                continue
            t=time.perf_counter()
            q,p,k,ok,cold,x=array(v,j,dest)
            assert np.array_equal(q,expected)
            assert np.array_equal(bank,np.load(dest/f'{v}{j}.npz')['bank'])
            assert not np.intersect1d(g[tr[b[tr]==i]],g[np.r_[q,bank]]).size
            assert not np.isin(h[bank],[j^1,8,9]).any()
            s=cold+x@w[j^1]
            s[~ok]=-1e6
            order=np.argsort(-s,1,kind='stable')[:,:K]
            get=lambda a:np.take_along_axis(a,order,1)
            assert get(ok).all() and (np.diff(np.sort(get(p),1),axis=1)>0).all()
            raw=np.load(dest/f'full_{v}{j}.npz')['raw']
            aligned=raw[np.arange(len(q))[:,None],order[:,:W]]
            idx=np.full(50000,-1,'i')
            idx[g[bank]]=bank
            r=idx[get(p)]
            assert np.array_equal(r>=0,get(k))
            rv,edge=fields(q,get(p)[:,:W],r[:,:W],v,*ctx)
            save(path,q=q,p=get(p),s=get(s).astype('f'),k=get(k),cold=get(cold)[:,:W],raw=aligned,
                 review=rv,edge=edge,panel=key,seconds=time.perf_counter()-t)
    return key

def context():
    doc=torch.as_tensor(vectors('passage',50000),device=DEVICE)
    doc=normalize(doc-doc.mean(0),dim=-1).half()
    x=read()[0]
    x-=x[design()[1][:N]==0].mean((0,1))
    r=normalize(torch.as_tensor(x,device=DEVICE),dim=-1).half()
    z=np.load(R/'v332_family/local.npz')
    return doc,r,z['meta'][:N],z['digest'][:N]

def mine(i,key):
    dest=folder(i)
    path=dest/'mined.npz'
    if path.exists():return
    g,f,tr,b,h=design()
    (q,p,k,s),obs=load(parts(i),dest,key,prefix='train')
    (ev,p0,_,s0),held=load([i*2,i*2+1])
    assert np.array_equal(np.unique(q),tr[b[tr]!=i])
    assert np.array_equal(np.unique(ev),tr[b[tr]==i])
    assert not np.intersect1d(g[q],g[ev]).size
    model,fit,lost,tm=fit_softmax(obs,q,p,g)
    start=time.perf_counter()
    pred=infer(model,held,False)
    elapsed=time.perf_counter()-start
    cp=dest/'decoder.pt'
    if not cp.exists():torch.save(model.state_dict(),cp)
    else:
        old=torch.load(cp,weights_only=True)
        for n,x in model.state_dict().items():torch.testing.assert_close(old[n],x)
    save(path,q=ev,score=pred,train=fit,model=sha(cp),history=lost,seconds=tm,infer=elapsed,
         peak=torch.cuda.max_memory_allocated()/2**20,inner=key)
    print('outer',i,len(fit),len(ev)//2,round(tm,1),flush=True)

def fit_softmax(obs,rows,p,g):
    from bridge_fit import EPOCHS
    event=p[:,:W]==g[rows,None]
    y=np.where(event.any(1),event.argmax(1),-1).reshape(2,-1)
    ix=np.flatnonzero((y>=0).any(0))
    target=torch.as_tensor(y,device=DEVICE)
    start=time.perf_counter()
    torch.manual_seed(SEED+56)
    rng=np.random.default_rng(SEED+56)
    net=Evidence().to(DEVICE)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.02,fused=True)
    trace=[]
    for e in range(EPOCHS):
        order=rng.permutation(ix)
        total=torch.zeros((),device=DEVICE)
        for j in range(0,len(order),64):
            u=torch.as_tensor(order[j:j+64],device=DEVICE)
            sl=torch.cat([u,u+y.shape[1]])
            opt.zero_grad(set_to_none=True)
            z=forward(net,obs,sl,False).reshape(2,len(u),W)
            cost=risk('softmax',z,target[:,u],None)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            total+=cost.detach()*len(u)
        trace.append(total.item()/len(order))
    return net,rows[ix],trace,time.perf_counter()-start

def run():
    torch.set_num_threads(3)
    verified()
    ctx=context()
    for i in range(4):
        dest=folder(i)
        prerequisites=[stem(i,j).with_suffix('.npz') for j in range(4) if i!=j]
        prerequisites.append(dest/'sources.json')
        while not all(p.exists() for p in prerequisites):time.sleep(4)
        key=materialize(i,ctx)
        mine(i,key)

if __name__=='__main__':
    with threadpool_limits(3):run()

"""Train-only paired test of language transferred from other products.
Labels select diagnostic pairs only. Full-slate training uses separate inputs.
"""
import numpy as np
import torch
from torch.nn.functional import normalize
from bridge_embed import R,N,read as individual,save
from identity_control import vectors,verified
from scope_fit import design,threadpool_limits,WIDTH
from scope_residual import collect
from scope_decision import record,read
from nest_windows import path,allowed
from local_postings import matrix,OUT

DIR=R/'other_products'
DIR.mkdir(exist_ok=True)

def pairs(reader='local_era'):
    (q,p,k,_),s,_,_=collect(reader,'race')
    g=design()[0]
    p=p[:,:WIDTH]
    row=np.arange(len(q))
    match=p==g[q,None]
    y=match.argmax(1)
    warm=k[row,y]
    rank=1+(s>s[row,y,None]).sum(1)
    gap=np.where((k==warm[:,None])&~match,np.abs(s-s[row,y,None]),np.inf)
    use=match.any(1)&(rank>=6)&(gap.min(1)<.2)
    opp=gap.argmin(1)
    take=np.column_stack([y,opp])
    return q[use],np.take_along_axis(p,take,1)[use],warm[use],rank[use],(s[row,y]-s[row,opp])[use]

def token():
    from sklearn.preprocessing import normalize as unit
    t=matrix('q')[:N].tocsr().astype('f')
    df=np.load(OUT/'layout.npz')['df']
    t.data=np.sqrt(t.data)*np.log(50001/(df[t.indices]+.5))
    return unit(t)
def put(x):return torch.as_tensor(x,device='cuda')
def embeddings():
    g,f,tr,b,h=design()
    docs=put(vectors('passage',50000))
    v=put(individual()[0])
    v=normalize(v-v[f[:N]==0].mean((0,1)),dim=-1)
    q=put(vectors('fit',N))
    q=normalize(q-q[f[:N]==0].mean(0),dim=1)
    return normalize(docs-docs.mean(0)),q,v

def vote(q,d):
    z=np.asarray(d)
    a=(z>0)+.5*(z==0)
    _,ix=np.unique(q,return_inverse=True)
    se=np.linalg.norm(np.bincount(ix,weights=a-a.mean()))/len(ix)
    return [float(a.mean()),float(se),int(len(a))]

@torch.inference_mode()
def run():
    dst=DIR/'probe.json'
    if dst.exists():return read(dst)
    verified()
    g,f,tr,b,h=design()
    q,p,warm,r,gap=pairs()
    text=token()
    d,x,w=embeddings()
    c=normalize(w.mean(1))
    info={'prior':gap}
    for i in range(4):
        ids=np.flatnonzero(b[q]==i)
        a=q[ids];items=p[ids]
        pool=allowed((i,))
        assert not np.intersect1d(g[pool],g[a]).size
        neighbors=np.load(path((i,)))
        for mode in ['catalog_lex','catalog_dense']:
            u=d[items]
            if mode=='catalog_lex':
                near=neighbors['ids'][items]
                strength=put(neighbors['weights'][items])
            else:
                sim=u@d[g[pool]].T
                sim.masked_fill_(put(items)[:,:,None]==put(g[pool]),-2.)
                strength,idx=sim.topk(16,dim=2)
                near=pool[idx.cpu().numpy()]
            assert not (g[near]==items[:,:,None]).any() and np.isin(near,pool).all()
            weights=strength.clamp_min(0).square()
            weights=weights/weights.sum(2,True).clamp_min(.0001)
            def add(label,values):
                if torch.is_tensor(values):values=values.cpu().numpy()
                delta=values[:,0]-values[:,1]
                info.setdefault(mode+'_'+label,np.zeros(len(q)))[ids]=delta
            def agg(y):return (y*weights[...,None]).sum(2)
            def cos(a,b):return (a*b).sum(-1)
            dc=agg(d[g[near]])
            for key,v in [('single',c),('bundle',x)]:
                vm=agg(v[near])
                z=v[a,None]
                add(key+'_direct',cos(z,u))
                add(key+'_history',cos(z,normalize(vm,dim=-1)))
                add(key+'_residual',cos(z,vm-dc))
                add(key+'_specificity',cos(z-vm,u-dc))
                add(key+'_transport',cos(z,normalize(u+vm-dc,dim=-1)))
                add(key+'_fixed_tangent',cos(z-u,vm-dc))
            other=text[near.ravel()].multiply(text[np.repeat(a,32)]).sum(1).A1.reshape(*near.shape)
            add('lexical',(other*weights.cpu().numpy()).sum(2))
            # Appearance in similar reviews vs appearance in those products' listings.
            sem=(w[a,None,:,None,:]@c[near].transpose(-1,-2)[:,:,None]).squeeze(-2)
            sim=(sem*weights[:,:,None,:]).sum(3)
            add('strongest',sim.amax(2))
            add('weakest',sim.amin(2))
            add('maximum',sem.amax(3).mean(2))
    result={}
    for role,ix in [('cold',~warm),('warm',warm)]:
        result[role]={k:vote(q[ix],val[ix]) for k,val in info.items()}
        print(role,ix.sum(),[(k,round(d[0],3)) for k,d in result[role].items()])
    return record(dst,result)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

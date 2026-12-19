"""Within-category prediction from ordered pairs of distinct reviews.
Use a fixed donor split that is disjoint even from the inner training lists.
No product or category assignment of an evaluated listing is an input.
"""
import time,subprocess
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize,one_hot
from relation_probe import individual,design,verified,vectors,N,save,threadpool_limits
from buyer_leaf import donors
from aspect_title import read_title
from scope_fit import sha

ROOT=Path('outputs/witness_tensor')
ROOT.mkdir(exist_ok=True)
FILE=ROOT/'projections.npz'
LABELS=['mean','self','cross','broken']
def gram(m):
    # m[...,i,j] = dot(x_i,z_j). Remove pairs with i=i' or j=j'.
    t=m.sum((-1,-2))
    a=m.square().sum((-1,-2))
    u=t.square()-m.sum(-2).square().sum(-1)-m.sum(-1).square().sum(-1)+a
    return torch.stack([t/25,a/25,u/400])

def kernels(x,n):
    ref=x[:n].flatten(0,1)
    diag=gram(x@x.transpose(1,2)).clamp_min(1.e-8).sqrt()
    blocks=[]
    for a in range(0,len(x),80):
        rows=x[a:a+80]
        m=(rows.flatten(0,1)@ref.T).reshape(len(rows),5,n,5).transpose(1,2)
        block=gram(m)/(diag[:,a:a+len(rows),None]*diag[:,None,:n])
        blocks.append(block.cpu())
    z=torch.cat(blocks,1).cuda()
    torch.testing.assert_close(z[:,:n].diagonal(dim1=1,dim2=2),torch.ones(3,n,device='cuda'),atol=.0003,rtol=.0003)
    return z

def test():
    a=torch.randn(2,5,12)
    x,y=a
    v=gram(x@y.T)
    def pair(p):
        return torch.stack([torch.outer(t,u) for i,t in enumerate(p) for j,u in enumerate(p) if i!=j]).mean(0)
    torch.testing.assert_close(v[-1],(pair(x)*pair(y)).sum())
    torch.testing.assert_close(v,gram(x[[2,0,3,4,1]]@y.flip(0).T))
    z=x.flip(0).clone()
    z[1:]=0
    torch.testing.assert_close(gram(z@y.T)[-1],torch.tensor(0.),atol=1.e-6,rtol=0.)

def tensor(a):return torch.as_tensor(a,device='cuda')
def projection(src,tr,g,c,obs,catalog):
    n=len(src)
    t=one_hot(tensor(c).long(),500).float()
    weights=t.T/t.sum(0).clamp_min(1)[:,None]
    x=tensor(obs[np.r_[src,tr]]).float()
    x=normalize(x-x[:n].mean((0,1)),dim=2)
    # Label-blind centering of reviews: preserve the same transform at inference.
    K=kernels(x,n)
    del x
    # Center only the sources. Left projection during fitting is applied to
    # both the kernel and response, never to the held query rows.
    def center_rows(a):return a-t@(weights@a)
    def prepare(z):
        kc=z-(z@t)@weights
        mat=center_rows(kc[:n])
        mat=(mat+mat.T)/2
        mat.diagonal().add_(1.)
        return torch.linalg.cholesky(mat),kc[n:]
    targets=[]
    for doc in catalog:
        d=tensor(doc[g[src]]).float()
        targets.append(center_rows(d))
    y=torch.cat(targets,1)
    w,held=prepare(K[0])
    coeff=torch.cholesky_solve(y,w)
    linear=held@coeff
    # Apply second-order kernels to the residual of the mean kernel.
    # Ridge=1 so y - H y equals the solved coefficient in training space.
    perm=np.arange(n)
    rng=np.random.default_rng(304127)
    for j in np.unique(c):
        i=rng.permutation(np.flatnonzero(c==j))
        perm[i]=np.roll(i,1)
    assert np.array_equal(c[perm],c)
    values=[linear]
    for j in (1,2):
        w,held=prepare(K[j])
        values.append(held@torch.cholesky_solve(coeff,w))
    values.append(held@torch.cholesky_solve(coeff[tensor(perm)],w))
    result=torch.stack(values).view(4,len(tr),2,-1)
    assert torch.isfinite(result).all()
    return result.half().cpu().numpy()

@torch.inference_mode()
def run():
    test()
    if FILE.exists():return
    start=time.perf_counter()
    receipt=verified()
    g,f,tr,b,h=design()
    src=np.flatnonzero(f==0)
    c=donors()[src]
    assert not np.intersect1d(g[tr],g[src]).size and np.all(c>=0)
    obs=individual()[0]
    norm=lambda x:(x-x.mean(0))/np.linalg.norm(x-x.mean(0),axis=1,keepdims=True).clip(1.e-6)
    catalog=[norm(z) for z in (vectors('passage',50000),read_title())]
    projections=projection(src,tr,g,c,obs,catalog)
    dst=ROOT/'catalog.npy'
    d=np.stack(catalog,1).astype('f2')
    if dst.exists():assert np.array_equal(d,np.load(dst))
    else:np.save(dst,d)
    elapsed=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated()/2**20
    save(FILE,src=src,q=tr,v=projections,labels=LABELS,receipt=receipt,catalog=sha(dst),
         commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         elapsed=elapsed,peak=peak)
    print('donors / omitted / seconds / MiB',len(src),len(tr),round(elapsed,2),round(peak))
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(3):run()

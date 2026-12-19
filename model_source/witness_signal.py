"""Score test on product-held slates. No coefficient fitting on held outcomes."""
import numpy as np
import torch
from scipy.special import softmax
from witness_tensor import ROOT,FILE,LABELS,design,tensor,verified,sha,threadpool_limits
from scope_residual import collect
from scope_decision import read,record
from buyer_slate import DIR as BUY

class Pair:
    def __init__(self):
        a=np.load(FILE)
        g,f,tr,b,h=design()
        assert a['receipt']==verified() and list(a['labels'])==LABELS
        src=a['src']
        assert np.array_equal(src,np.flatnonzero(f==0)) and not np.intersect1d(g[tr],g[src]).size
        assert np.array_equal(tr,a['q']) and a['catalog']==sha(ROOT/'catalog.npy')
        self.d=tensor(np.load(ROOT/'catalog.npy'))
        self.y=tensor(a['v'].transpose(1,0,2,3))
        t=np.full(len(g),-1,'i')
        t[tr]=np.arange(len(tr))
        self.t=t
    @torch.no_grad()
    def score(self,q,p):
        assert np.all(self.t[q]>=0)
        out=[]
        for j in range(0,len(q),120):
            sl=slice(j,j+120)
            doc=self.d[tensor(p[sl])].transpose(1,2).float()
            guess=self.y[tensor(self.t[q[sl]])].transpose(1,2).float()
            out.append((doc@guess.transpose(2,3)).transpose(1,2).cpu().numpy())
        return np.concatenate(out)

def contrast(z,w):
    return z-(w[:,:,None]*z).sum(1,keepdims=True)

def test_score(y,z,w):
    v=contrast(z,w)
    d=(v*y[:,:,None]).sum(1)
    return np.round(d.sum(0)/np.sqrt((d*d).sum(0)).clip(1.e-9),3).tolist()

def run():
    dst=ROOT/'score_test.json'
    if dst.exists():return read(dst)
    (q,p,k,_),s,_,_=collect('sibling_map','race')
    leaf=np.load(BUY/'train_leaf.npz')['x'][:,:50,3]>0
    orig=np.load(BUY/'train_expanded.npz')
    assert np.array_equal(orig['q'],q) and np.array_equal(orig['p'][:,:50],p[:,:50])
    g=design()[0]
    p=p[:,:50]
    raw=Pair().score(q,p).mean(2)
    y=p==g[q,None]
    valid=(y&~k).any(1)
    assert np.unique(q[valid]).size==valid.sum()
    s,y,raw,k,leaf,q=[a[valid] for a in (s,y,raw,k,leaf,q)]
    w=softmax(np.where(k,-np.inf,s),1)
    rank=1+(s>s[y,None]).sum(1)
    # Project away pre-existing evidence using the label-free softmax inner product.
    v=contrast(np.dstack([s,raw]),w)
    X=v[:,:,:3].reshape(-1,3)
    B=v[:,:,3:].reshape(-1,2)
    beta=np.linalg.lstsq(X*np.sqrt(w.ravel())[:,None],B*np.sqrt(w.ravel())[:,None],rcond=None)[0]
    res=np.dstack([raw,(B-X@beta).reshape(len(y),50,2)])
    stats=dict(columns=LABELS+['cross_partial','broken_partial'],score=test_score(y,res,w))
    print('score test',len(y),stats['score'])
    # One nearest cold competitor per product. A category agreement here is a
    # prediction made from the donor bank, not a held label.
    for name,mask in [('cold',~k),('shared',leaf&~k)]:
        dist=np.where(mask&~y,np.abs(s-s[y,None]),np.inf)
        j=dist.argmin(1)
        gap=dist.min(1)
        ok=(gap<=.2)&(rank>=6)&mask[y]
        m=res[y]-res[np.arange(len(q)),j]
        for suffix,keep in [('',ok),('_mid',ok&(rank>=21))]:
            wins=np.round(((m[keep]>0)+.5*(m[keep]==0)).mean(0),4).tolist()
            stats[name+suffix]=[int(keep.sum()),wins]
            print(name+suffix,int(keep.sum()),wins)
    return record(dst,stats)
if __name__=='__main__':
    with threadpool_limits(2):run()

"""Exact competition when bids are revealed in a random order.
Scores are anonymous paired gaps with shuffled columns, no product keys."""
import hashlib,math,time,itertools
import numpy as np
import torch

def counts(p):
    # Compare each offer under either information state with each OTHER
    # rival before and after observing its own bid. Ties do not outrank.
    lo,hi=p.unbind(-1)
    valid=lo>-1000000
    out=[]
    for target in (lo,hi):
        x=target[:,:,None]
        common=valid[:,:,None]&(~torch.eye(p.shape[1],device=p.device,dtype=torch.bool))[None]
        a=(lo[:,None,:]>x)&common
        b=(hi[:,None,:]>x)&common
        fixed=(a&b).sum(2,dtype=torch.int32)
        plus=b.sum(2,dtype=torch.int32)-fixed
        minus=a.sum(2,dtype=torch.int32)-fixed
        out.append(torch.stack([torch.where(valid,fixed,1000),plus,minus],-1))
    return torch.stack(out,2)

def law(count,k=10):
    # Given the focal item's random reveal time t, r rising and s falling
    # items lead it with binomial laws of parameters t and 1-t. Integrate
    # their product over the same t, rather than assuming independence.
    keep=count[...,0]<k
    c=count[keep].long()
    code=c[:,0]*1000000+c[:,1]*1000+c[:,2]
    key,reverse=torch.unique(code,return_inverse=True)
    f,a,b=(key//1000000)[:,None],(key//1000%1000)[:,None],(key%1000)[:,None]
    r,s=torch.tril_indices(k,k,device=c.device)
    r=(r-s)[None]
    s=s[None]
    possible=(r<=a)&(s<=b)&(r+s+f<k)
    left,right=(r+b-s).clamp_min(0),(s+a-r).clamp_min(0)
    fac=torch.arange(1205,device=c.device,dtype=torch.float64).add(1).lgamma()
    def choose(n,u):return fac[n]-fac[u]-fac[(n-u).clamp_min(0)]
    w=(choose(a,r)+choose(b,s)+fac[left]+fac[right]-fac[a+b+1]).exp()*possible
    value=torch.stack([w.sum(1),(w*(k-f-r-s)/k).sum(1)],1)
    ans=torch.zeros((*keep.shape,2),device=c.device,dtype=torch.float32)
    ans[keep]=value[reverse].float()
    assert ans.isfinite().all() and ans.max()<=1.000001 and ans.min()>=0.
    return ans

def brute():
    rng=np.random.default_rng(304081)
    x=rng.integers(0,16,(4,7,2))
    ans=[]
    for a in x:
        y=[]
        for j in range(len(a)):
            other=np.delete(a,j,0)
            inds=np.array(list(itertools.product([0,1],repeat=len(other))))
            wt=np.array([1/(len(a)*math.comb(len(other),int(u))) for u in inds.sum(1)])
            score=other[np.arange(len(other)),inds]
            better=(score[:,:,None]>a[j]).sum(1)
            y.append(np.stack([wt@(better<4),wt@np.maximum(0.,1.-better/4.)],1))
        ans.append(y)
    return x,np.array(ans)

if __name__=='__main__':
    fn='/content/dec18_revelation.npy'
    a=np.load(fn,allow_pickle=False)
    assert a.dtype==np.int32 and a.shape==(13439,600,2)
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    raw,w=brute()
    out=law(counts(torch.from_numpy(raw).cuda()),4)
    diff=abs(out.cpu().numpy()-w).max()
    assert diff<1.e-6
    x=torch.from_numpy(a).cuda()
    c=torch.cat([counts(z) for z in x.split(64)])
    z=law(c)
    torch.testing.assert_close(z[:5],law(counts(x[:5].flip(1))).flip(1))
    assert not z[x[:,:,0]==-1000000].any()
    result=z.cpu().numpy().astype('f2')
    np.savez_compressed('/content/dec18_crossings.npz',chance=result,seconds=time.perf_counter()-t,
             peak=torch.cuda.max_memory_allocated()/2**20,digest=hashlib.sha256(open(fn,'rb').read()).hexdigest())
    print('finished',torch.cuda.get_device_name(),round(time.perf_counter()-t,3),float(diff))

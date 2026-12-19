"""Integrate the descending order statistics of independent false offers.
For a threshold, seller i exceeds it with probability p_i. The coefficient
of z^m in prod_i(1-p_i + p_i*z) is P(exactly m sellers exceed it). Sum
the survival curve for rank j over each adjacent pair of support points."""
from pathlib import Path
import time,hashlib
import numpy as np
import torch

def integrate(v,logcost):
    n,m,k=v.shape
    weights=(-logcost).softmax(2)
    support=v.flatten(1).sort(dim=1).values.contiguous()
    wins=(v[:,:,:,None]>support[:,None,None,:-1])
    p=(wins*weights[:,:,:,None]).sum(2).clamp(0,1).double()
    pmf=torch.ones_like(p[:,:1])
    pad=torch.zeros_like(pmf)
    for a in p.split(1,dim=1):
        pmf=torch.cat((pmf*(1-a),pad),1)+torch.cat((pad,pmf*a),1)
    surv=pmf[:,1:].flip(1).cumsum(1).flip(1)
    ordered=support.double()
    def moment(z):return z[:,:1]+(surv*z.diff(dim=1)[:,None,:]).sum(2)
    mean=moment(ordered)
    sd=(moment(ordered.square())-mean.square()).clamp_min(0.).sqrt()
    return torch.stack((mean,sd),2)

def brute(v,c):
    n,m,k=v.shape
    labels=torch.cartesian_prod(*[torch.arange(k,device=v.device)]*m)
    a=torch.arange(m,device=v.device)
    w=(-c).double().softmax(2)[:,a,labels].prod(-1)
    x=v[:,a,labels].double().sort(dim=-1,descending=True).values
    mu=(x*w.unsqueeze(-1)).sum(1)
    sd=((x-mu.unsqueeze(1)).square()*w.unsqueeze(-1)).sum(1).sqrt()
    return torch.stack((mu,sd),2)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    src=Path('/content/dec18_null.npy')
    dst=Path('/content/dec18_prices.npz')
    assert not dst.exists()
    a=np.load(src,allow_pickle=False)
    assert a.shape[1:]==(10,2,10) and a.dtype==np.float16 and np.isfinite(a).all()
    device=torch.cuda.get_device_name(0)
    print(device,len(a),sha(src)[:16],flush=True)
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    result=[]
    for start in range(0,len(a),4096):
        x=torch.as_tensor(a[start:start+4096],device='cuda',dtype=torch.float64)
        v=x[:,:,0];c=x[:,:,1]
        if start==0:
            y=v[:5,:4];z=c[:5,:4]
            err=(integrate(y,z)-brute(y,z)).abs().max().item()
            assert err<1.e-5
            print('brute 10000',err,flush=True)
        result.append(integrate(v,c).float().cpu().numpy())
    data=np.vstack(result)
    assert np.isfinite(data).all() and (np.diff(data[:,:,0],axis=1)<.00001).all()
    np.savez(dst,x=data,digest=sha(src),seconds=time.perf_counter()-t,
             peak=torch.cuda.max_memory_allocated()/2**20,device=device)
    print('finished',data.shape,round(time.perf_counter()-t,2),sha(dst)[:16],flush=True)
if __name__=='__main__':main()

"""Standalone T4 quadrature. Inputs are anonymous sorted gaps only.
Compare an exchangeable background of excesses to a background with one
right-tail draw. Integrate over the location of that draw and the null law.
"""
import hashlib,math,time
from pathlib import Path
import numpy as np
import torch

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def kernels(device,m=64):
    # Flat mixture over shapes and log scales, plus the exponential null.
    a=(torch.arange(m,dtype=torch.float64,device=device)+.5)/m
    xi=torch.cat([torch.zeros(1,device=device),a-.5])
    scale=(math.log(4)*(2*a-1)).exp()
    return xi[:,None,None],scale[None,:,None]

def integrate(x,law):
    # The scale nuisance parameter is relative to the observed mean gap.
    # This is a conditional shape statistic, not an absolute hit probability.
    z=x/x.mean(-1,keepdim=True).clamp_min(1.e-6)
    xi,scale=law
    a=z[:,None,None,:]/scale
    b=xi*a
    hazard=torch.where(xi==0,a,torch.log1p(b.clamp_min(-1+1.e-14))/xi)
    loglike=(-torch.log(scale)-(1+xi)*hazard).sum(-1)
    loglike=loglike.masked_fill((b<=-1).any(-1),-torch.inf)
    # f_special / f_null = alpha * S_null^(alpha - 1).
    # A log-uniform shift in survival strength, shared by both cohorts.
    lr=torch.logsumexp(torch.stack([math.log(alpha)+(1-alpha)*hazard
                         for alpha in (.125,.25,.5)]),0)-math.log(3)
    out=[]
    for sl in [slice(0,1),slice(1,None)]:
        g=loglike[:,sl].flatten(1)
        post=g.log_softmax(1)
        v=torch.logsumexp(post[:,:,None]+lr[:,sl].flatten(1,2),1)
        out.append(torch.cat([torch.logsumexp(v,1,keepdim=True)-math.log(x.shape[1]),v[:,:10]],1))
    return torch.stack(out,1)

def main():
    p=Path('/content/dec18_excess.npy')
    out=Path('/content/dec18_integrated.npz')
    assert not out.exists()
    x=np.load(p,allow_pickle=False)
    assert x.ndim==2 and x.shape[1]==19 and x.dtype==np.float16
    assert np.isfinite(x).all() and x.min()>=0 and x.max()<200 and (np.diff(x,axis=1)<=0).all()
    torch.cuda.reset_peak_memory_stats()
    print('device',torch.cuda.get_device_name(0),'input',x.shape,flush=True)
    t=time.perf_counter()
    law=kernels('cuda')
    a=torch.as_tensor(x,dtype=torch.float64,device='cuda')
    values=[]
    for j in range(0,len(x),128):
        b=a[j:j+128]
        y=integrate(b,law)
        if not j:
            torch.testing.assert_close(y[:4],integrate(b[:4]*2,law))
            torch.testing.assert_close(y[:1],integrate(b[:1],law))
        values.append(y.float().cpu().numpy())
        if j%32768==0:print('rows',j,'seconds',round(time.perf_counter()-t,1),flush=True)
    z=np.concatenate(values)
    assert np.isfinite(z).all()
    np.savez(out,values=z,digest=digest(p),seconds=time.perf_counter()-t,
             device=torch.cuda.get_device_name(0),peak=torch.cuda.max_memory_allocated()/2**20)
    print('finished',len(z),round(time.perf_counter()-t,2),digest(out)[:16],flush=True)

if __name__=='__main__':main()

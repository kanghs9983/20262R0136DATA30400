"""Generate complete null simulations on Colab. Only 10 rounded
correlations per anonymous panel, plus an independent control."""
import numpy as np
import torch
import hashlib,time

def unpack(a):
    c=np.tile(np.eye(5),(len(a),1,1))
    i,j=np.triu_indices(5,1)
    c[:,i,j]=c[:,j,i]=a*.001
    return c

def synthetic(power):
    net=torch.quasirandom.SobolEngine(5,scramble=True,seed=192781)
    u=net.draw_base2(power,dtype=torch.float64)
    return torch.special.ndtri(u.clamp(1.e-10,1.-1.e-10)).float()

def knots(power):
    return np.unique(np.rint(np.geomspace(1,2**power,136)).astype(np.int64))-1

def quantile(noise,cov,k):
    # Constant shrinkage guards singular ties in the rounded observations.
    root=torch.linalg.cholesky(cov*.997+torch.eye(5,device=cov.device)*.003)
    x=noise@root.transpose(1,2)
    y=-torch.log((torch.special.erfc(x*.7071067811865476)*.5).clamp_min(1.e-16))
    t=y.sort(dim=-1,descending=True).values.cumsum(2)
    z=t.transpose(1,2).contiguous()
    return z.sort(dim=2,descending=True).values.index_select(2,k)

def run():
    path='/content/dec18_corr.npy'
    power=19
    a=np.load(path,allow_pickle=False)
    assert a.dtype==np.int16 and a.shape[1]==10 and abs(a).max()<=1000
    cov=unpack(np.vstack([np.zeros((1,10),a.dtype),a]))
    assert np.linalg.eigvalsh(cov).min()>-.002
    t=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    noise=synthetic(power).cuda()
    k=torch.as_tensor(knots(power),device='cuda')
    out=[]
    for i,v in enumerate(torch.as_tensor(cov,dtype=torch.float32,device='cuda').split(32)):
        out.append(quantile(noise,v,k).cpu().numpy())
        if i%60==0:print('simulation',i,round(time.perf_counter()-t,2),flush=True)
    curve=np.vstack(out)
    assert np.isfinite(curve).all() and (np.diff(curve,axis=2)<=0).all()
    elapsed=time.perf_counter()-t
    peak=torch.cuda.max_memory_allocated()/2**20
    digest=hashlib.sha256(open(path,'rb').read()).hexdigest()
    np.savez('/content/dec18_curves.npz',curve=curve,power=power,seconds=elapsed,
             peak=peak,digest=digest,positions=knots(power))
    print('finished',torch.cuda.get_device_name(),curve.shape,elapsed,peak,digest[:16])
if __name__=='__main__':run()

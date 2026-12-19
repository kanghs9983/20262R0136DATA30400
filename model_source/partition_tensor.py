"""Sufficient summaries of the local anonymized five-vertex numeric packet.
Colab computes all partitions, without knowing the actual one or any labels.
"""
import hashlib,time
from pathlib import Path
import numpy as np
import torch

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def describe(x):
    t=x.float()/127.
    i,j=torch.triu_indices(5,5,1,device=x.device)
    side=torch.nn.functional.one_hot(i,5)+torch.nn.functional.one_hot(j,5)
    same=side[:,i]+side[:,j]
    d=t[:,:50].reshape(-1,10,5)
    h=t[:,50:].reshape(-1,5,2)
    def measure(w,x,m):
        idx=w.nonzero()[:,1].reshape(10,m)
        return x[:,idx]
    left=d
    across=measure(same==1,d,6)
    right=measure(same==0,d,3)
    def stats(z):return torch.cat([z.mean(2),z.amin(2),z.amax(2)],-1)
    # Candidate-free competing evidence. Preserve the tails of the distances.
    intrinsic=torch.cat([left,stats(right),stats(across)],2)
    a=measure(side==1,h,2)
    b=measure(side==0,h,3)
    # Remove the component of each semantic similarity explained by the
    # tested product. Residual cohesion can be high for an outside pair.
    top=h[:,i];bot=h[:,j]
    denom=((1-top.square())*(1-bot.square())).clamp_min(.02).sqrt()
    residual=((1-d[:,:,:1]-top*bot)/denom).clip(-1,1)
    within=measure(same==0,residual,3).mean(2)
    cross=measure(same==1,residual,6).mean(2)
    product=torch.cat([stats(a),stats(b),residual,within,cross],2)
    return torch.cat([intrinsic,product],2)

def main():
    src=Path('/content/dec18_unordered.npy')
    out=Path('/content/dec18_partitions.npz')
    assert not out.exists()
    a=np.load(src,allow_pickle=False)
    assert a.ndim==2 and a.shape[1]==60 and a.dtype==np.int8
    print(torch.cuda.get_device_name(0),len(a),sha(src)[:16],flush=True)
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    x=torch.tensor(a,device='cuda')
    pieces=[]
    for k in range(0,len(x),8192):
        data=describe(x[k:k+8192])
        if k==0:
            torch.testing.assert_close(describe(x[:3]),data[:3])
            null=x[:3].clone();null[:,50:]=0
            torch.testing.assert_close(describe(null)[:,:,:35],data[:3,:,:35])
        pieces.append(data.half().cpu().numpy())
    z=np.vstack(pieces)
    assert z.shape==(len(x),10,53) and np.isfinite(z).all()
    np.savez(out,x=z,digest=sha(src),seconds=time.perf_counter()-start,
             device=torch.cuda.get_device_name(0),peak=torch.cuda.max_memory_allocated()/2**20)
    print('finished',z.shape,round(time.perf_counter()-start,1),sha(out)[:16],flush=True)
if __name__=='__main__':main()

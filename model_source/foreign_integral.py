"""Colab numeric integral. All ten partitions are evaluated symmetrically.
No training, target labels, texts, split identities or embeddings."""
import time,hashlib
from pathlib import Path
import numpy as np
import torch

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def coordinates(device):
    a,b=torch.triu_indices(5,5,1,device=device)
    side=torch.nn.functional.one_hot(a,5)+torch.nn.functional.one_hot(b,5)
    inside=(side[:,a]+side[:,b])
    contrast=(inside==1).float()/6-(inside==2).float()/2-(inside==0).float()/6
    direction=(1.-side)/3.-side/2.
    return contrast,direction

def describe(x):
    edge,orientation=coordinates(x.device)
    z=x.float()/127.
    distances=z[:,:50].view(-1,10,5)
    angles=z[:,50:].view(-1,5,2)
    # Symmetric cohesion and asymmetric evidence for the three from the candidate.
    gap=edge@distances
    align=orientation@angles
    scale=x.new_tensor([.06,.08,.13,.08,.22,.055,.055],dtype=torch.float32)
    return torch.cat([gap,align],2)/scale

def directions(device):
    s=torch.quasirandom.SobolEngine(8,scramble=True,seed=304621).draw(512).to(device)
    w=-s[:,:7].clamp_min(.0001).log()
    # Marginalize plausible relative reliability, including weak channels.
    mass=torch.exp2(s[:,7:]*3-1)
    return mass*w[:,:5]/w[:,:5].sum(1,keepdim=True),mass*w[:,5:]/w[:,5:].sum(1,keepdim=True)
def compute(z,draw):
    a,b=draw
    coherence=z[:,:,:5]@a.T
    alignment=z[:,:,5:]@b.T
    def norm(t):return (10*t.softmax(1).mean(2)).log()
    return torch.stack([norm(coherence),norm(coherence-alignment),norm(coherence+alignment)],2)

def main():
    p=Path('/content/dec18_unordered.npy')
    out=Path('/content/dec18_cut.npz')
    assert not out.exists()
    data=np.load(p,allow_pickle=False)
    assert data.ndim==2 and data.shape[1]==60 and data.dtype==np.int8
    assert data[:,:50].min()>=0
    print('device',torch.cuda.get_device_name(0),data.shape,digest(p)[:16],flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.backends.cuda.matmul.allow_tf32=False
    y=torch.tensor(data,device='cuda')
    start=time.perf_counter()
    u=directions(y.device)
    res=[]
    for i in range(0,len(data),4096):
        z=describe(y[i:i+4096])
        v=compute(z,u)
        if not i:
            torch.testing.assert_close(compute(z[:3],u),v[:3])
            torch.testing.assert_close(compute(z[:3].flip(1),u),v[:3].flip(1))
            z[:,:,-2:]=0
            s=compute(z[:4],u)
            torch.testing.assert_close(s[:,:,2],v[:4,:,0])
        res.append(v.cpu().numpy())
        if i%131072==0:print('rows',i,round(time.perf_counter()-start,1),flush=True)
    scores=np.vstack(res)
    assert np.isfinite(scores).all()
    np.testing.assert_allclose(np.exp(scores).mean(1),1.,atol=.00002)
    np.savez(out,ratio=scores,digest=digest(p),seconds=time.perf_counter()-start,
        peak=torch.cuda.max_memory_allocated()/2**20,device=torch.cuda.get_device_name(0))
    print('finished',scores.shape,round(time.perf_counter()-start,1),digest(out)[:16],flush=True)
if __name__=='__main__':main()

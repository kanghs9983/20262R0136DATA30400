"""v287. Preserve all six query/reference relations and the five document alignments."""
import time
import numpy as np
import torch
from torch.nn.functional import normalize
from fusion_benchmark import DIR,VEC,LOCAL
from paired_vectors import Encoder
from local_history import inputs,SLOTS,N,H

@torch.inference_mode()
def build(extra=False):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    def tensor(x):return torch.as_tensor(x,device=device)
    now=time.perf_counter()
    g,meta,digest=inputs()
    rev=np.full(50000,-1,int)
    rev[g]=np.arange(len(g))
    saved=np.load(VEC/'input.npz')
    model=Encoder(int(saved['size'])).to(device).eval()
    model.load_state_dict(torch.load(VEC/'catalog.pt',map_location=device,weights_only=True))
    data={k:tensor(saved[k]) for k in ('review','rw','title','tw','body','bw')}
    reviews=torch.cat([model.words(x,w) for x,w in zip(
                 data['review'].flatten(0,1).split(1024),data['rw'].flatten(0,1).split(1024))]).reshape(-1,5,192)
    docs=torch.cat([model.document(data,s)[0] for s in torch.arange(50000,device=device).split(1024)])
    # One original row was excluded from all vector training. Do not invent its vector.
    reviews=torch.cat([reviews,torch.zeros_like(reviews[:1])])
    m=tensor(meta)
    for v,(l,r) in SLOTS.items():
        for mode in ('fit','eval'):
            if extra and mode!=('fit' if extra=='fit' else 'eval'):continue
            key=f'{v}_train_add' if extra=='fit' else f'{v}_supplement'
            path=DIR/(key+'_edges.npz' if extra else f'{v}_{mode}_edges.npz')
            if path.exists():continue
            z=np.load(DIR/(key+'.npz') if extra else VEC/f'bank_{v}_{mode}.npz')
            pool=z['pool'];ref=rev[pool]
            q=z['query']
            assert (ref>=0).all() and not set(l)&set(r)
            if mode=='fit':assert q.max()<N and ref.max()<N
            else:assert np.array_equal(q,np.arange(H,H+4000))
            blocks=[]
            for h in range(0,len(pool),96):
                s=slice(h,h+96)
                ix=tensor(q[s]);j=tensor(ref[s]);p=tensor(pool[s]).long()
                assert not ((digest[q[s]][:,l][:,None,:,None]==digest[ref[s]][:,:,r][:,:,None,:]).any((2,3))&z['valid'][s]).any()
                a=reviews[ix][:,l]
                b=reviews[j][:,:,r]
                d=docs[p]
                # Preserve per-review coherence, conditional on a common description.
                ad=a@d.transpose(1,2)
                bd=(b*d[:,:,None]).sum(-1)
                ab=(a[:,None]@b.transpose(-1,-2))
                left=ad.transpose(1,2).unsqueeze(-1).expand_as(ab)
                right=bd.unsqueeze(2).expand_as(ab)
                residual=ab-left*right
                mi=m[ix][:,l][:,None,:,None,:]
                mj=m[j][:,:,r][:,:,None,:,:]
                delta=(mi-mj).abs()
                dt=delta[...,0]
                # Subtract log local review span, to separate long-lived from tightly clustered products.
                span=mj[...,0].amax(-1,keepdim=True)-mj[...,0].amin(-1,keepdim=True)
                edge=torch.stack([ab,residual,left,right,torch.log1p(dt),torch.log1p(dt/(1+span)),
                             delta[...,1],delta[...,2],delta[...,3]],-1)
                blocks.append(edge.half().cpu().numpy())
            arr=np.concatenate(blocks)
            assert np.isfinite(arr).all()
            np.savez(path,x=arr,elapsed=time.perf_counter()-now,
                     peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else np.nan)
            print(v,mode,arr.shape,round(time.perf_counter()-now,1),flush=True)

if __name__=='__main__':build()

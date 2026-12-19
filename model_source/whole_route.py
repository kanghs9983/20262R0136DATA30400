"""Retrieve against every item in the existing split-specific memory.
Save top 300 and all original in-bank scores without reading hit labels."""
import time
import numpy as np
import torch
from torch import nn
from whole_bank import (BANK,D,FIT,Inputs,Density,train,stats,ARMS,SLOTS,R,V,WIDTH,
                        sha,save,pace,threadpool_limits,commit,design)

SOURCE=R/'oof_race/slate_train.npz'
def dest(v,j):return D/f'bank_{v}_{j}.npz'
def source(v,j):return BANK/f'{v}{j}.npz'
def proof(v,j):return [sha(FIT),sha(SOURCE),sha(source(v,j))]

def fixed():
    net=nn.ModuleList([Density(False),Density(True)])
    net.load_state_dict(torch.load(FIT.with_suffix('.pt'),map_location='cpu',weights_only=True))
    return net.eval().cuda()

def score(net,left,right):
    a,x,z,bad=stats(left,right)
    out=torch.stack([a*20,*[m(a,x,z) for m in net]])
    assert out.isfinite().all()
    return out.masked_fill(bad[None],-1.e6),bad

@torch.inference_mode()
def retrieve(data,net,q,ref,v,p,k):
    g=design()[0]
    l,r=SLOTS[v]
    assert len(set(l+r))==5 and not set(l)&set(r)
    left=data.side(q,l)
    right=data.side(ref,r)
    gallery=g[ref]
    assert len(np.unique(gallery))==len(gallery)
    idx=np.full(50000,-1,'i')
    idx[gallery]=np.arange(len(ref))
    orig=idx[p]
    assert np.array_equal(orig>=0,k)
    ans=[];scores=[];all_scores=[];bad_pairs=0
    for i in range(0,len(q),48):
        sl=slice(i,i+48)
        logits,bad=score(net,tuple(a[sl] for a in left),right)
        if i==0:
            one,_=score(net,tuple(a[:1] for a in left),right)
            torch.testing.assert_close(one,logits[:,:1],atol=.018,rtol=.002)
        bad_pairs+=int(bad.sum())
        ids=torch.as_tensor(orig[sl],device='cuda',dtype=torch.long)
        within=logits.gather(2,ids.clamp_min(0)[None].expand(len(ARMS),-1,-1))
        within=within.masked_fill(ids[None]<0,-1.e6)
        top,take=logits.topk(WIDTH,dim=2)
        assert top.min()>-1.e5
        ans.append(gallery[take.cpu().numpy()])
        scores.append(top.cpu().numpy())
        all_scores.append(within.cpu().numpy())
    return np.concatenate(ans,1),np.concatenate(scores,1),np.concatenate(all_scores,1),bad_pairs

def run():
    assert FIT.exists()
    x=Inputs()
    train(x)  # checks the completed checkpoint and the disjoint donor set
    net=fixed()
    g,f,tr,b,h=design()
    a=np.load(SOURCE)
    assert np.array_equal(a['q'],np.tile(tr,2))
    p,k=a['p'],a['k']
    for num,v in enumerate(V):
        for j in range(8):
            file=dest(v,j)
            if file.exists():
                assert np.load(file)['proof'].tolist()==proof(v,j)
                continue
            torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter()
            z=np.load(source(v,j))
            q,ref=z['q'],z['bank']
            assert np.array_equal(q,tr[h[tr]==j]) and (f[ref]<3).all()
            assert not np.isin(q,x.train).any() and not np.isin(h[ref],j^1).any()
            order=np.searchsorted(tr,q)+num*len(tr)
            assert np.array_equal(a['q'][order],q)
            y,s,u,bad=retrieve(x,net,q,ref,v,p[order],k[order])
            sec=time.perf_counter()-t
            save(file,q=q,ids=y,score=s,within=u,bad=bad,bank_size=len(ref),
                 seconds=sec,proof=proof(v,j),arms=ARMS,commit=commit(),
                 peak=torch.cuda.max_memory_allocated()/2**20)
            if j%2==1:
                print(v,j+1,'banks',len(ref),'seconds last',round(sec,1),flush=True)
                pace()

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

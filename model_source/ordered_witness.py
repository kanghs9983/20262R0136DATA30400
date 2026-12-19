"""v252. Does local token order explain residual evidence beyond the review sets?"""
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from conditional_blocks import OUT as OLD,BASE,CAP,VIEWS,Evidence,split,load_tokens

OUT=OLD.parent/"v252_order"


@torch.no_grad()
def edges(q,d,w,panel,positions):
    # Each document token is connected to the first occurrence in each review.
    b,k=panel.shape
    lookup=torch.full((b,5,len(w)),999.,device="cuda")
    lookup.scatter_reduce_(2,q,positions,reduce="amin")
    doc=d[panel.clamp_min(0)]
    tail=doc[:,:,82:]
    pre=doc[:,:,:82].sort(2).values.contiguous()
    ix=torch.searchsorted(pre,tail.contiguous()).clamp_max(81)
    fresh=pre.gather(2,ix)!=tail
    idx=torch.arange(b,device="cuda")[:,None,None]
    loc=lookup.transpose(1,2)[idx,tail]
    weight=w[tail]
    planes=[]
    for step in [1,2,4]:
        left,right=loc[:,:,:-step],loc[:,:,step:]
        span=right-left
        ok=(fresh[:,:,:-step]|fresh[:,:,step:])&(tail[:,:,:-step]!=tail[:,:,step:])
        credit=ok*weight[:,:,:-step]*weight[:,:,step:]
        close=(span.abs()<=6)&(span!=0)
        values=[(span==step),close] if step==1 else [close]
        for val in values:
            edge=credit*val.sum(-1)
            planes.append(F.pad(edge,(0,2+step)).view(b,k,54,8).sum(3))
    return torch.stack(planes,3).half().cpu().numpy()


def tensors(ids,items):
    if (OUT/"encoded.npz").exists():
        return
    t=time.perf_counter()
    key,r,d,_,sp=load_tokens()
    docs=np.load("outputs/v192_catalog_passage/catalog.npz")["tokens"]
    assert np.array_equal(ids,key) and np.array_equal(d,docs[:,:82])
    df=np.bincount(np.concatenate([np.unique(x) for x in docs]),minlength=30522)
    weight=np.log(50001/(df+1))
    weight[df>5000]=0.
    weight[sp]=0.
    w=torch.tensor(weight/5,device="cuda",dtype=torch.float32)
    r,d=[torch.as_tensor(a.astype(np.int64),device="cuda") for a in (r,docs)]
    rng=torch.Generator(device="cuda").manual_seed(252)
    real=torch.arange(r.size(2),device="cuda").float().expand_as(r)
    random=torch.rand(r.shape,device="cuda",generator=rng).masked_fill(r==int(sp[0]),2.)
    # Random ranks of nonpadding tokens, preserving their complete multiset.
    shuffled=random.argsort(dim=2).argsort(dim=2).float()
    for name,panel,first in [("blind",items,0)]+[(v,np.load(CAP/(v+".npz"))["items"],16000) for v in VIEWS]:
        for suffix,offset,pos in [("",0,real),("_null",15200 if first==0 else 0,shuffled)]:
            length=len(panel)-offset
            x=np.lib.format.open_memmap(OUT/(name+suffix+".npy"),"w+",dtype=np.float16,shape=(length,panel.shape[1],54,4))
            for i in range(0,length,64):
                sl=slice(i,i+64)
                data=torch.as_tensor(panel[offset:][sl],device="cuda",dtype=torch.long)
                s=slice(first+offset+i,first+offset+i+len(data))
                x[sl]=edges(r[s],d,w,data,pos[s])
            x.flush()
    np.savez(OUT/"encoded.npz",seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20)


class Ordered(Evidence):
    def __init__(self):
        super().__init__()
        self.conv[0]=nn.Conv1d(11,12,3,padding=1,bias=False)

    def forward(self,x):
        b,k=x.shape[:2]
        h=self.conv(x.reshape(-1,54,11).float().transpose(1,2))
        return self.readout(torch.cat([h.amax(2),h.sum(2)/4],1)).view(b,k)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    ids,train,fold=split()
    items=np.load(BASE/"items.npz")["items"]
    tensors(ids,items)
    torch.manual_seed(251)
    net=Ordered().cuda()
    target=items[train]==ids[train,None]
    use=np.flatnonzero(target.any(1))
    tix=torch.as_tensor(target.argmax(1),device="cuda")
    scores=np.load(BASE/"scores.npz")
    assert np.array_equal(scores["fold"],fold)
    old=torch.as_tensor(scores["oof"][:,:64],device="cuda")
    def panel(name,suffix=""):
        a=np.load(OLD/(name+".npy"),mmap_mode="r")
        b=np.load(OUT/(name+suffix+".npy"),mmap_mode="r")
        return a[-len(b):],b
    def combine(x,ix):
        return torch.from_numpy(np.concatenate([z[ix] for z in x],axis=-1)).cuda()
    path=OUT/"span.pt"
    if not path.exists():
        t=time.perf_counter()
        x=panel("blind")
        opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.05)
        rng=np.random.default_rng(251)
        for epoch in range(5):
            ix=rng.permutation(use)
            for first in range(0,len(ix),96):
                s=ix[first:first+96]
                loss=F.cross_entropy(old[s]+net(combine(x,train[s])),tix[s])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        torch.cuda.synchronize()
        torch.save(dict(state=net.state_dict(),train=time.perf_counter()-t),path)
    saved=torch.load(path,weights_only=True,map_location="cuda")
    net.load_state_dict(saved["state"])
    net.eval()
    t=time.perf_counter()
    out={}
    with torch.no_grad():
        for name in ["blind",*VIEWS]:
            for suffix in ["","_null"]:
                x=panel(name,suffix)
                n=4800 if name=="blind" else 4000
                x=[z[-n:] for z in x]
                out[name+suffix]=np.vstack([net(combine(x,slice(i,i+128))).cpu().numpy() for i in range(0,n,128)])
    np.savez(OUT/"neural.npz",**out,train=saved["train"],fit=len(use),seconds=time.perf_counter()-t,
             peak=torch.cuda.max_memory_allocated()/2**20)
    print("span order",len(use),round(saved["train"],2),flush=True)


if __name__=="__main__":
    main()

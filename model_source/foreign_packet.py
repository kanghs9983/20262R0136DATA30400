"""Randomly shuffled five-way comparisons. Keep all item, slot, query, split
and answer mappings local. A row contains only coarsened pairwise distances
and two cosines per anonymous vertex. No dates, ratings or review vectors."""
import time
import numpy as np
import torch
from tail_export import R,sha,save,folds,design,commit,threadpool_limits
from donor_challenge import leaders,V
from marginal_panel import file,inputs
from graph_inputs import CAT,origin
from whole_bank import Inputs,SLOTS,manifest
from setwise_train import pace
D=R/'foreign_pair'
D.mkdir(exist_ok=True)
MAP=D/'join.npz'
TRANSFER=D/'anonymous.npy'
RESULT=D/'moments.npz'
def source():return [*manifest(),sha(CAT),*[sha(file(n)) for n in ('race','link')]]
def pool():
    g,f,tr,b,h=design()
    panels={};banks=[]
    for tag,q,p,k,s in folds():
        v=np.repeat(np.arange(2),len(q)//2)
        w=np.take_along_axis(p,leaders(p,k,s),1)
        assert np.take_along_axis(k,leaders(p,k,s),1).all()
        addresses=lambda m:(v[:,None]*len(g)+q[:,None])*50000+m
        id0=addresses(w)
        if not tag.isnumeric():
            z=np.load(file(tag))
            assert z['proof'].tolist()==inputs(tag) and np.array_equal(z['q'],q)
            id0=np.c_[id0,addresses(z['w'])]
        banks.append(id0.ravel())
        panels[tag]=(q,id0,w)
    keys=np.unique(np.concatenate(banks))
    data={}
    for tag,(q,id0,w) in panels.items():
        data[tag+'_row']=q
        data[tag+'_at']=np.searchsorted(keys,id0).astype('i')
        data[tag+'_first']=w
    return keys,data

@torch.inference_mode()
def pack():
    clock=time.perf_counter()
    if MAP.exists():
        a=np.load(MAP)
        assert a['proof'].tolist()==source() and sha(TRANSFER)==a['packet']
        return
    assert not TRANSFER.exists()
    keys,data=pool()
    _,f,tr,_,_=design()
    y,local=anonymous(keys,tr,f<3)
    np.save(TRANSFER,y,allow_pickle=False)
    save(MAP,**data,**local,packet=sha(TRANSFER),proof=source(),seconds=time.perf_counter()-clock,
         peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
    print('anonymous',y.shape,TRANSFER.stat().st_size,sha(TRANSFER)[:16],flush=True)
    pace()

@torch.inference_mode()
def anonymous(keys,allowed,eligible,*,buyer_only=False):
    a=Inputs()
    assert origin()[1]==sha(CAT)
    g,f,_,_,_=design()
    inv=np.full(50000,-1,'i')
    ok=np.flatnonzero(eligible)
    inv[g[ok]]=ok
    cat=torch.as_tensor(np.load(CAT),device='cuda',dtype=torch.float16)
    rng=np.random.default_rng()
    order=rng.permutation(len(keys))
    who=keys[order]
    view=who//50000//len(g)
    q=who//50000%len(g)
    m=who%50000
    r=inv[m]
    assert np.isin(q,allowed).all()
    if not buyer_only:
        assert (r>=0).all()
        assert eligible[r].all() and not np.isin(g[r],g[~eligible]).any()
    slots=np.array([SLOTS[v][0]+SLOTS[v][1] for v in V])
    perm=rng.random((len(who),5)).argsort(1)
    assert np.array_equal(np.unique(view),np.arange(1 if buyer_only else 2))
    # The unordered query pair index is a LOCAL training target.
    pairs=np.array(np.triu_indices(5,1)).T
    pair=((perm[:,pairs]<2).all(2))
    assert (pair.sum(1)==1).all()
    idx=np.broadcast_to(q[:,None],perm.shape).copy() if buyer_only else np.where(perm<2,q[:,None],r[:,None])
    cols=np.take_along_axis(slots[view],perm,1)
    send=[]
    l,h=torch.triu_indices(5,5,1,device='cuda')
    for start in range(0,len(q),2048):
        sl=slice(start,start+2048)
        row,slot,item=[torch.as_tensor(v[sl],device='cuda',dtype=torch.long) for v in (idx,cols,m)]
        dig=a.digest[row,slot]
        valid=torch.as_tensor(perm[sl]<2,device='cuda')
        same=(dig[:,l]==dig[:,h])&(valid[:,l]!=valid[:,h])
        if not buyer_only and same.any():raise ValueError('matched text across a supplied pair')
        x=a.x[row,slot]
        y=a.meta[row,slot]
        d=(y[:,l]-y[:,h]).abs()
        align=x@cat[item].transpose(1,2)
        dist=torch.stack([1-(x@x.transpose(1,2))[:,l,h].float(),
                         d[:,:,0].log1p()/9.,d[:,:,1]/4.,d[:,:,2]/8.,d[:,:,3]],-1)
        values=torch.cat([dist.flatten(1),align.float().flatten(1)],1)
        send.append((values.clamp(-1,1)*127.).round().to(torch.int8).cpu().numpy())
    y=np.vstack(send)
    assert y.shape==(len(keys),60) and np.isfinite(y).all()
    if buyer_only:return y,dict(restore=order.argsort())
    return y,dict(keys=keys,correct=pair.argmax(1)[order.argsort()].astype('u1'),restore=order.argsort())
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):pack()

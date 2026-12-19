"""Observed review order statistics under a candidate-specific gallery of
unrelated buyers. Match the marginal distribution and category mix in a
control which breaks the five-review grouping, never the query's grouping."""
import time
import numpy as np
import torch
from torch.nn.functional import normalize
from donor_challenge import D,design,save,sha,commit,threadpool_limits,pace
from graph_inputs import CAT,origin
from deep_inputs import FILE,EXTRA,ADDED,CACHE
from deep_records import reader
from bridge_embed import read
from buyer_leaf import donors

EDGES=D/'tail.npz'
ARMS=['category_shuffle','intact']
def lineage():return [sha(p) for p in [FILE,EXTRA,ADDED,CACHE,CAT]]
def control(y):
    rng=np.random.default_rng(304917)
    idx=np.broadcast_to(np.arange(len(y))[:,None],(len(y),5)).copy()
    for key in np.unique(y):
        rows=rng.permutation(np.flatnonzero(y==key))
        for j in range(5):
            idx[rows,j]=np.roll(rows,j)
    assert (y[idx]==y[:,None]).all()
    assert np.array_equal(np.sort(idx,axis=0),np.broadcast_to(np.arange(len(y))[:,None],idx.shape))
    return idx*5+np.arange(5)

def tail(ref,truth,rows):
    # The j-th strongest review should be compared with the j-th strongest
    # review of another buyer, irrespective of which review attained it.
    n=len(ref[0])
    ordered=ref.sort(dim=2,descending=True).values
    scores=ordered.transpose(1,2).sort(dim=2).values.contiguous()
    value=truth.sort(dim=1,descending=True).values
    # Segmented search without copying all donor distributions per edge.
    # Each interval [4*i-1,4*i+1] is separate, and comparisons stay on float64.
    shift=4.*torch.arange(scores.shape[0]*5,dtype=torch.float64,device='cuda').reshape(-1,5)
    edges=shift[rows]+value.double()
    raw=(scores.double()+shift[:,:,None]).flatten()
    rank=torch.searchsorted(raw,edges)-(shift[rows]/4).long()*n
    assert ((rank>=0)&(rank<=n)).all()
    return -torch.log((n-rank.float()+.5)/(n+1.))

@torch.inference_mode()
def run():
    if EDGES.exists():
        z=np.load(EDGES)
        assert z['sources'].tolist()==lineage() and z['arms'].tolist()==ARMS
        return
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    origin()
    g,f,tr,b,h=design()
    ids=np.flatnonzero(f==0)
    y=donors()[ids]
    assert len(ids)==3840 and (y>=0).all()
    perm=control(y)
    rd=reader()
    keys=rd.keys
    q,p=keys//50000,keys%50000
    assert np.isin(q,tr).all() and not np.isin(p,g[ids]).any()
    raw=read()[0][ids]
    x=normalize(torch.tensor(raw-raw.mean((0,1)),device='cuda'),dim=2).flatten(0,1)
    catalog=torch.tensor(np.load(CAT),device='cuda').float()
    assert catalog.shape==(50000,2,1024)
    order=p.argsort()
    val=torch.tensor(rd.x[:,:,:2],device='cuda')
    out=torch.empty((2,len(keys),5,2),device='cuda')
    loc=np.searchsorted(p[order],np.arange(0,50000+400,400))
    remix=torch.as_tensor(perm.flatten(),device='cuda')
    for j,(a,b) in enumerate(zip(loc[:-1],loc[1:])):
        lo=400*j
        keys0=order[a:b]
        idx=torch.as_tensor(keys0,dtype=torch.long,device='cuda')
        rows=torch.as_tensor(p[keys0]-lo,dtype=torch.long,device='cuda')
        for k in range(2):
            scores=catalog[lo:lo+400,k]@x.T
            for t,s in enumerate((scores.index_select(1,remix),scores)):
                z=s.reshape(len(scores),len(ids),5)
                raw=tail(z,val[idx,:,k],rows)
                out[t,idx,:,k]=raw
                if j==0:
                    cmp=(z[rows[:40]].sort(2,descending=True).values>=
                         val[idx[:40],:,k].sort(1,descending=True).values[:,None]).sum(1)
                    check=-torch.log((cmp.float()+.5)/(len(ids)+1.))
                    torch.testing.assert_close(check,raw[:40])
        if j%30==29:pace()
    assert loc[-1]==len(keys) and out.isfinite().all()
    x=out.cpu().numpy()
    save(EDGES,sources=lineage(),keys=keys,arms=ARMS,values=x.astype('f2'),
         commit=commit(),seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    print('edges',len(keys),'reassigned',int((perm//5!=np.arange(len(ids))[:,None]).sum()),
          'seconds',round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

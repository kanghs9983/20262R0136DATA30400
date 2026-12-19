"""Fixed full-list comparison. Both arms have identical natural targets,
review encodings, batches, capacity and schedule. No historic inference.
"""
import time
import numpy as np
import torch
from duel_relay_words import D,EDGES,sha,save,commit,threadpool_limits
from duel_relay_net import Hybrid,Jury,ARMS
from deep_records import prepared,train_rows,design
from deep_train import fit,checked as old,meta as original
from setwise_train import pace

def model(i,tag):return D/f'{tag}{i}.pt'
def receipt(i):return D/f'fit{i}.npz'
def proof(i):return [sha(original(i)),sha(EDGES)]
def checked(i):
    a=np.load(receipt(i))
    assert a['proof'].tolist()==proof(i) and a['arms'].tolist()==ARMS
    assert a['models'].tolist()==[sha(model(i,t)) for t in ARMS]
    prior=old(i)
    assert np.array_equal(a['q'],prior['train']) and np.array_equal(a['target'],prior['target'])
    assert np.isfinite(a['loss']).all()
    return a

def train(rd,i):
    t=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    q,p,k,s,tgt=train_rows(i)
    parent=old(i)
    assert np.array_equal(q,parent['train']) and np.array_equal(tgt,parent['target'])
    gold,_,tr,b,_=design()
    assert not np.isin(gold[tr[b[tr]==i]],gold[q]).any()
    assert (p[np.arange(len(p)),tgt]==gold[q]).all() and not k[np.arange(len(p)),tgt].any()
    target=torch.as_tensor(tgt,dtype=torch.long,device='cuda')
    hist=[];training=[]
    x=prepared(rd,q,p,k,s)
    for arm in ARMS:
        def initialized(mu,std):return Jury(mu,std,arm=="duel")
        # Accumulate per batch to keep the maximum allocation below 3 GiB.
        total=tot2=cnt=0
        for ids in np.array_split(np.arange(len(q)),30):
            y=x[2][ids][x[1][ids]]
            total+=y.sum((0,1),dtype=torch.float64)
            tot2+=y.square().sum((0,1),dtype=torch.float64)
            cnt+=y.size(0)*5
        center=total/cnt
        scale=((tot2-center*total)/(cnt-1)).clamp_min(1.e-8).sqrt()
        del y
        torch.cuda.synchronize()
        start=time.perf_counter()
        loss=fit(i,'deep',x,target,None,center.float(),scale.float(),
                 factory=initialized,destination=model(i,arm))
        sec=time.perf_counter()-start
        training.append(sec)
        hist.append(loss)
        print(i,arm,len(q),'fit seconds',round(sec,1),'nll',np.round(loss[::8],4),flush=True)
        pace()
    save(receipt(i),proof=proof(i),q=q,target=tgt,arms=ARMS,loss=hist,
         models=[sha(model(i,t)) for t in ARMS],train=training,seconds=time.perf_counter()-t,
         peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())

def run():
    rd=None
    for i in range(4):
        if not receipt(i).exists():
            if rd is None:rd=Hybrid()
            train(rd,i)
            torch.cuda.empty_cache()
        checked(i)
    print('verified all nested graph inputs',flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

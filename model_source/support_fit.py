"""Matched nested graph likelihood training. Nothing from a held view
enters optimization, centering, role inference, or the independent control."""
import time,sys
import torch
import numpy as np
from binding_graph_fit import (parent,old,verify_old,train_rows,prepared,fit,
      pace,save,design,sha,commit,threadpool_limits)
from support_incidence import D,LINK,EDGES
from support_graph import Field,Certificate

ARMS=['independent','joint']
def audit(i,tag):return D/f'{tag}_{i}.npz'
def model(i,tag):return audit(i,tag).with_suffix('.pt')
def proof(i):return [sha(parent(i)),sha(old(i,'duel')),sha(LINK),sha(EDGES)]
def checked(i,tag):
    a=np.load(audit(i,tag))
    assert a['proof'].tolist()==proof(i) and a['weights']==sha(model(i,tag))
    src=verify_old(i)
    assert np.array_equal(src['q'],a['q']) and np.array_equal(src['target'],a['target'])
    assert np.isfinite(a['loss']).all()
    return a

def train(rd,i):
    begin=time.perf_counter()
    parent_fit=verify_old(i)
    q,p,k,s,y=train_rows(i)
    g,_,tr,b,_=design()
    assert not np.intersect1d(g[q],g[tr[b[tr]==i]]).size
    assert np.array_equal(parent_fit['q'],q) and np.array_equal(parent_fit['target'],y)
    assert np.array_equal(p[np.arange(len(y)),y],g[q])
    torch.cuda.reset_peak_memory_stats()
    target=torch.as_tensor(y,dtype=torch.long,device='cuda')
    x=prepared(rd,q,p,k,s)
    norm=torch.load(old(i,'duel'),map_location='cpu',weights_only=True)
    mu,std=[norm[k].cuda() for k in ['mu','std']]
    ready=time.perf_counter()-begin
    for tag in ARMS:
        if audit(i,tag).exists():continue
        def build(m,v):return Certificate(m,v,tag=='joint')
        t=time.perf_counter()
        loss=fit(i,'deep',x,target,None,mu,std,factory=build,destination=model(i,tag))
        sec=time.perf_counter()-t
        save(audit(i,tag),q=q,target=y,loss=loss,fit=sec,prepare=ready,commit=commit(),
             proof=proof(i),weights=sha(model(i,tag)),peak=torch.cuda.max_memory_allocated()/2**20)
        print(i,tag,len(q),round(sec,1),round(loss[-1],5),flush=True)
        pace()

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        rd=None
        for i in range(4):
            if any(not audit(i,t).exists() for t in ARMS):
                assert '--verify' not in sys.argv
                if rd is None:rd=Field()
                train(rd,i)
                torch.cuda.empty_cache()
            for t in ARMS:checked(i,t)
            print('checked',i,flush=True)

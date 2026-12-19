"""Train the product identity decision, marginalizing a latent permutation.
No marks or terms from another request enter this query. The product and
its order are chosen by the existing omitted 300-item panel.
"""
import time
import numpy as np
import torch
from torch import nn
from mark_binding import D,OBS,sources,table,sha,save,design,commit,threadpool_limits
from duel_relay_fit import (Hybrid,Jury,EDGES,train_rows,prepared,fit,
                           model as old,checked as verify_old,receipt as parent,pace)

def model(i):return D/f'jury{i}.pt'
def audit(i):return model(i).with_suffix('.npz')
def proof(i):return [sha(OBS),sha(EDGES),sha(parent(i)),sha(old(i,'duel'))]
def check(i):
    prior=verify_old(i)
    z=np.load(audit(i))
    assert z['proof'].tolist()==proof(i) and z['hash']==sha(model(i))
    assert np.array_equal(prior['q'],z['q']) and np.isfinite(z['loss']).all()
    return z

class Evidence(Hybrid):
    def __init__(self):
        super().__init__()
        a=np.load(OBS)
        assert a['proof'].tolist()==sources()
        self.tr=a['q']
        # No truth, fit weights, or genuine-score outcomes in the inputs.
        w=a['marks']
        unit=np.array([2,1,1,2,1,1,1,1,2,2],'f')
        self.w=((w-w.mean(1,keepdims=True))/unit).astype('f')

    def panel(self,q,p,k,s):
        j=np.searchsorted(self.tr,q)
        assert np.array_equal(q,self.tr[j])
        common,edges,other=super().panel(q,p,k,s)
        return common,(*edges,torch.from_numpy(self.w[j]).cuda()),other

class Binding(Jury):
    def __init__(self,mu,std):
        super().__init__(mu,std,True)
        self.attribute=nn.Linear(12,10,bias=False)
        nn.init.zeros_(self.attribute.weight)
        self.register_buffer('perm',table('cpu'))

    def modes(self,s,live,x,ix,valid,attr,record,w):
        pre=super().forward(s,live,x,ix,valid,attr,record,'graph_mlp')
        # The assignment score has unit arithmetic mean likelihood ratio
        # over all 120 matchings on each listing. Marginalizing it gives
        # exactly pre. Scores start there and remain unchanged on ties.
        h=self.encoder(((x-self.mu)/self.std).clamp(-5,5))
        a=self.attribute(h-h.mean(2,keepdim=True))
        pair=a@w[:,None].transpose(-1,-2)
        all_logits=pair.flatten(2)@self.perm
        offset=all_logits.log_softmax(-1)+4.787491742782046
        identity=offset[...,0]
        shifted=offset[...,33]  # lexicographic (1,2,3,4,0)
        return torch.stack([pre,pre+shifted.masked_fill(~live,0),pre+identity.masked_fill(~live,0)])

    def forward(self,s,live,x,ix,valid,attr,record,w,arm):
        return self.modes(s,live,x,ix,valid,attr,record,w)[-1]

def train(rd,i):
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    prior=verify_old(i)
    q,p,k,s,y=train_rows(i)
    assert np.array_equal(prior['q'],q) and np.array_equal(y,prior['target'])
    g,_,tr,b,_=design()
    assert not np.isin(g[q],g[tr[b[tr]==i]]).any()
    x=prepared(rd,q,p,k,s)
    # The only buffers borrowed are the fit-only means and variances of
    # these very same examples. All learned weights are newly initialized.
    ref=torch.load(old(i,'duel'),map_location='cpu',weights_only=True)
    mu,std=[ref[tag].cuda() for tag in ('mu','std')]
    target=torch.as_tensor(y,device='cuda',dtype=torch.long)
    start=time.perf_counter()
    loss=fit(i,'deep',x,target,None,mu,std,factory=Binding,destination=model(i))
    sec=time.perf_counter()-start
    save(audit(i),proof=proof(i),hash=sha(model(i)),q=q,loss=loss,fit_seconds=sec,
         seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
    print(i,len(q),np.round(loss[::8],5),round(sec,1),flush=True)
    pace()

def run():
    assert torch.equal(table('cpu')[:,33].reshape(5,5).argmax(1),torch.tensor([1,2,3,4,0]))
    rd=None
    for i in range(4):
        if not audit(i).exists():
            if rd is None:rd=Evidence()
            train(rd,i)
            torch.cuda.empty_cache()
        check(i)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

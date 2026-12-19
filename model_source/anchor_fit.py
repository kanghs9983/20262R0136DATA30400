"""Product-omitted kernel fits at the actual graph input. Reuse only
the normalization of the exact same training rows as the base graph."""
import time,sys
import torch
import numpy as np
from deep_records import design,prepared,train_rows,reader
from deep_train import fit,checked as prior,meta,model as old,threadpool_limits,pace,sha,save,commit
from anchor_kernel import Geometry,Kernel,CACHE
from support_incidence import D

ARMS={'anchor_to_candidate':5,'candidate_to_anchor':6}
def log(i,t):return D/f'anchor_{i}_{t}.npz'
def cp(i,t):return log(i,t).with_suffix('.pt')
def proof(i):return [sha(CACHE),sha(meta(i)),sha(old(i,'deep'))]
def check(i,t):
    before=prior(i)
    a=np.load(log(i,t))
    assert a['proof'].tolist()==proof(i) and a['model']==sha(cp(i,t))
    assert np.array_equal(a['q'],before['train']) and np.array_equal(a['target'],before['target'])
    assert np.isfinite(a['loss']).all()
    return a
def run(verify,*,arms=ARMS,log=log,cp=cp,check=check,proof=proof,geometry=Geometry,kernel=Kernel):
    g,_,tr,b,_=design()
    rd=None
    for i in range(4):
        if not all(log(i,t).exists() for t in arms):
            assert not verify
            if rd is None:rd=geometry()
            torch.cuda.reset_peak_memory_stats()
            t0=time.perf_counter()
            a=prior(i)
            q,p,k,s,y=train_rows(i)
            assert not np.intersect1d(g[q],g[tr[b[tr]==i]]).size
            assert np.array_equal(a['train'],q) and np.array_equal(a['target'],y)
            inp=prepared(rd,q,p,k,s)
            norm=torch.load(old(i,'deep'),weights_only=True,map_location='cpu')
            mu,std=[norm[n].cuda() for n in ('mu','std')]
            target=torch.as_tensor(y,dtype=torch.long,device='cuda')
            setup=time.perf_counter()-t0
            for t,direction in arms.items():
                if log(i,t).exists():continue
                def create(m,v):return kernel(m,v,direction)
                start=time.perf_counter()
                curve=fit(i,'deep',inp,target,None,mu,std,factory=create,destination=cp(i,t))
                seconds=time.perf_counter()-start
                save(log(i,t),q=q,target=y,loss=curve,fit=seconds,prepare=setup,commit=commit(),
                     model=sha(cp(i,t)),proof=proof(i),peak=torch.cuda.max_memory_allocated()/2**20)
                print(i,t,len(q),round(seconds,1),round(curve[-1],5),flush=True)
                pace()
            del inp
            torch.cuda.empty_cache()
        for t in arms:check(i,t)
        print('checked',i,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--verify' in sys.argv)

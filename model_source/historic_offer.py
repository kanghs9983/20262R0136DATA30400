"""Independent forward pass for a sealed historical panel. No outcomes."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from reader_transport import (identity,OUT,PACK,sha,setup,sanity,load,batch,embed,pause,
                             save,commit,FileLock,ROOTX,threadpool_limits)
from identity_control import vectors
from pinned_e5_large import OUT as V1
from donor_reader import CAT
import json
from torch.nn.functional import normalize
PACK=V1/'inputs.npz'
RULE=Path('research_locks/c114.json')
def file(t):return OUT/f'historic_{t}.npz'
def source(tag):return [sha(x) for x in (Path(__file__),OUT/(tag+'.pt'),PACK,Path('donor_reader.py'),RULE,CAT)]
@torch.no_grad()
def run(tag,check):
    q=np.arange(4000)
    assert tag=='open' and sha(RULE).startswith('6d1db392e0e7')
    base=vectors('query',4800)[800:]
    w=json.loads(RULE.read_bytes())['weights']['race']
    dst=file(tag)
    sig=source(tag)
    if dst.exists():
        z=np.load(dst)
        assert z['sig'].tolist()==sig and np.array_equal(z['q'],q)
        if not check:return
    else:assert not check
    ck,key,x,d=identity(tag)
    assert len(d)==3840 and base.shape==(4000,1024)
    torch.cuda.reset_peak_memory_stats()
    t=np.load(PACK)['query'][800:]
    net=setup()
    sanity(net,t,torch.as_tensor(base,device='cuda'),q[:3])
    cp=torch.load(ck,map_location='cpu',weights_only=True)
    assert cp['sig']==key and cp['tag']==tag and cp['done']==320
    load(net,cp['state'])
    tic=time.perf_counter()
    order=np.argsort(np.count_nonzero(t[q],1),kind='stable')
    if check:order=order[::37]
    result=np.empty((len(q),1024),'f')
    for j in range(0,len(order),6):
        if j%480==0:
            pause()
            print(tag,j,len(order),flush=True)
        ix=order[j:j+6]
        result[ix]=embed(net,batch(t,q[ix]),tag=='blocked').cpu().numpy()
    assert np.allclose(np.linalg.norm(result[order],axis=1),1.)
    center=x[d].mean(0)
    a=normalize(torch.tensor(base[order]-center,device='cuda'))
    b=normalize(torch.tensor(result[order]-center,device='cuda'))
    torch.backends.cuda.matmul.allow_tf32=False
    cat=normalize(torch.tensor(np.load(CAT),device='cuda').float().mean(1))
    residual=np.empty((len(order),50000),np.float32)
    contrast=a*w[0]+b*w[1]
    for j in range(0,len(order),128):
        residual[j:j+128]=(contrast[j:j+128]@cat.T).cpu().numpy()
    assert np.isfinite(residual).all()
    if check:
        assert np.max(abs(residual-z['delta'][order]))<.05
        cosine=(result[order]*z['u'][order]).sum(1)
        assert cosine.min()>.99995
        print(tag,'verified',len(order),float(cosine.min()))
    else:
        save(dst,q=q,u=result,delta=residual[np.argsort(order)],sig=sig,seconds=time.perf_counter()-tic,
             peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
        print(tag,'panel ready',len(q),round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with FileLock(str(ROOTX/'runner.lock'),timeout=2400),threadpool_limits(2):
        for t in ('open',):run(t,'--verify' in sys.argv)

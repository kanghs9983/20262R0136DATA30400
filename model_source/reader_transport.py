"""No warm/cold routing or per-query labels used by the new text encoder."""
import sys,time,hashlib
from pathlib import Path
import torch
import numpy as np
from torch.nn.functional import normalize
from donor_reader import (OUT,PACK,setup,verified,stamp,sha,vectors,load,batch,embed,
    sanity,design,FileLock,ROOTX,threadpool_limits,pause,save,commit)

def path(tag,block):return OUT/(tag+'_held_'+str(block)+'.npz')
def identity(tag):
    g,f,tr,b,_=design()
    d=np.where(f==0)[0]
    assert not np.intersect1d(g[d],g[tr]).size
    qvec=vectors('fit',15199)
    key=stamp()+[verified(),hashlib.sha256(qvec[d].tobytes()).hexdigest()]
    ck=OUT/(tag+'.pt')
    a=np.load(OUT/(tag+'.npz'))
    assert a['sig'].tolist()==key and str(a['checkpoint'])==sha(ck)
    assert np.array_equal(np.sort(a['q']),tr[b[tr]!=0])
    return ck,key,qvec,d
@torch.no_grad()
def run(tag,i,check):
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    assert tag in ('open','blocked') and i in range(4)
    g,f,tr,b,_=design()
    held=tr[b[tr]==i]
    target=path(tag,i)
    ck,key,x,d=identity(tag)
    sig=[sha(Path(__file__)),sha(ck),sha(PACK)]
    if target.exists():
        a=np.load(target)
        assert a['sig'].tolist()==sig and np.array_equal(a['q'],held)
        if not check:return
    else:assert not check
    assert not np.isin(g[d],g[held]).any()
    qvec=torch.as_tensor(x,device='cuda')
    center=qvec[d].mean(0)
    t=np.load(PACK)['fit']
    net=setup()
    sanity(net,t,qvec,d[:3])
    cp=torch.load(ck,map_location='cpu',weights_only=True)
    assert cp['sig']==key and cp['tag']==tag and cp['done']==320
    load(net,cp['state'])
    tic=time.perf_counter()
    perm=np.argsort(np.count_nonzero(t[held],1),kind='stable')
    delta=np.empty((len(held),1024),'f')
    if check:perm=perm[::24]
    for j in range(0,len(perm),6):
        if j%384==0:
            pause()
            print(tag,i,j,len(perm),flush=True)
        ix=perm[j:j+6]
        rows=held[ix]
        y=embed(net,batch(t,rows),tag=='blocked')
        if not j:
            single=embed(net,batch(t,rows[:1]),tag=='blocked')
            assert float((y[:1]*single).sum())>.99995
        delta[ix]=(32*(normalize(y-center)-normalize(qvec[rows]-center))).cpu().numpy()
    assert np.isfinite(delta[perm]).all()
    if check:
        delta0=a['delta'][perm]
        error=np.linalg.norm(delta[perm]-delta0,axis=1)
        assert error.max()<.25
        print(tag,'replayed',len(perm),round(float(error.max()),6))
    else:
        save(target,sig=sig,delta=delta,q=held,seconds=time.perf_counter()-tic,
            commit=commit(),peak=torch.cuda.max_memory_allocated()/2**20)
        print(tag,'held ready',len(perm),round(time.perf_counter()-tic,2))
if __name__=='__main__':
    with FileLock(str(ROOTX/'runner.lock'),timeout=3600),threadpool_limits(2):
        for tag in ['open','blocked']:run(tag,int(sys.argv[1]),'--verify' in sys.argv)

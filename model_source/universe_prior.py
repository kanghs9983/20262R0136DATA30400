"""Retain background acquisition scores on *training* rows for continued
maximum likelihood. These are in-fit, never used as training OOF predictions."""
import sys,time
import numpy as np
import torch
from universe_infer import (LOCK,inputs,C,D,files,src,load_net,weight,G,check,
                            sha,save,commit,pace,threadpool_limits)

X=D/'events'
X.mkdir(exist_ok=True)
DONOR=X/'train_score.npz'
def training(j):return C/f'fit_continuation_{j:03}.npy'
def source():return [sha(LOCK),sha(weight('all'))]
@torch.inference_mode()
def prepare():
    if DONOR.exists():
        assert np.load(DONOR)['proof'].tolist()==source()
        return
    t=time.perf_counter()
    assert np.load(LOCK)['source'].tolist()==inputs()
    a=check('donor')
    net,info=load_net('all',src())
    assert a['q'].tolist()==info['train']
    torch.backends.cuda.matmul.allow_tf32=True
    dig=[]
    for j,file in enumerate(files('donor')):
        dst=training(j)
        if not dst.exists():
            assert sha(file)==a['sha'][j]
            x=torch.from_numpy(np.load(file))
            z=torch.cat([net(v.cuda().float()).log_softmax(1).cpu() for v in x.split(12)])
            assert z.shape==(len(x),G)
            tmp=dst.with_suffix('.tmp.npy')
            np.save(tmp,z.numpy(),allow_pickle=False)
            tmp.rename(dst)
        out=np.load(dst)
        np.testing.assert_allclose(np.exp(out.astype('d')).sum(1),1.,atol=.00002)
        dig.append(sha(dst))
        if j%20==0:
            print('training score',j,round(time.perf_counter()-t,1),flush=True)
            pace()
    save(DONOR,q=a['q'],hashes=dig,seconds=time.perf_counter()-t,commit=commit(),proof=source())
    print('ready for continuation',len(a['q']),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):prepare()

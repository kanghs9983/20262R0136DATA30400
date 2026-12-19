"""Use both estimators over the same 50,000 products, before looking at outcomes."""
import sys,time
import numpy as np
import torch
from universe_train import (C,D,W,G,BLOCK,check,files,src,ARMS,load_net,weight,pace,
                            threadpool_limits,sha,manifest,commit)
from bridge_embed import save

LOCK=D/'locked.npz'
def path(j):return C/f'posterior_{j:04}.npy'
def inputs():return [sha(weight(t)) for t in ARMS]+[sha(manifest(t)) for t in ('donor','train')]

def forward(nets,x):
    out=[]
    for a in range(0,len(x),12):
        v=torch.from_numpy(x[a:a+12]).cuda().float()
        z=torch.stack([net(v) for net in nets],0)
        out.append(z.log_softmax(2).cpu().numpy())
    return np.concatenate(out,axis=1)

@torch.inference_mode()
def main(verify):
    if LOCK.exists() and not verify:
        assert np.load(LOCK)['source'].tolist()==inputs()
        return
    tic=time.perf_counter()
    a=check('train')
    donor=check('donor')
    assert not np.intersect1d(a['q'],donor['q']).size
    torch.backends.cuda.matmul.allow_tf32=True
    sig=src()
    nets=[load_net(t,sig)[0] for t in ARMS]
    positions=[]
    logs=[]
    digests=[]
    for j,file in enumerate(files('train')):
        if verify and j not in (0,53,108,159):continue
        assert sha(file)==a['sha'][j]
        x=np.load(file)
        dst=path(j)
        if dst.exists():
            z=np.load(dst)
            if verify:np.testing.assert_allclose(z,forward(nets,x),atol=1.e-4,rtol=.0001)
        else:
            assert not verify
            z=forward(nets,x)
            tmp=dst.with_suffix('.tmp.npy')
            np.save(tmp,z,allow_pickle=False)
            tmp.rename(dst)
        assert z.shape==(len(ARMS),len(x),G) and np.isfinite(z).all()
        np.testing.assert_allclose(np.exp(z.astype('d')).sum(2),1.,atol=2.e-5)
        near=np.argpartition(-z,300,axis=2)[:,:,:300]
        vals=np.take_along_axis(z,near,2)
        ix=np.argsort(-vals,axis=2,kind='stable')
        p=np.take_along_axis(near,ix,axis=2).astype('u2')
        v=np.take_along_axis(vals,ix,axis=2)
        assert (np.diff(v,axis=2)<=0).all()
        if verify:
            s=slice(j*BLOCK,(j+1)*BLOCK)
            old=np.load(LOCK)
            assert old['source'].tolist()==inputs() and old['hashes'][j]==sha(dst)
            np.testing.assert_array_equal(p,old['items'][:,s])
            np.testing.assert_array_equal(v,old['scores'][:,s])
        else:
            positions.append(p);logs.append(v);digests.append(sha(dst))
        if j%32==0:
            pace()
            print('frozen blocks',j,'elapsed',round(time.perf_counter()-tic,1),flush=True)
    if not verify:
        save(LOCK,q=a['q'],items=np.concatenate(positions,1),scores=np.concatenate(logs,1),source=inputs(),
             hashes=digests,commit=commit(),seconds=time.perf_counter()-tic,peak=torch.cuda.max_memory_allocated()/2**20)
    print('verified' if verify else 'locked',len(a['q']),G,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):main('--verify' in sys.argv)

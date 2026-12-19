"""Freeze three full-gallery event counterfactuals without labels."""
import sys,time
import numpy as np
import torch
from universe_events import (X,ARMS,LABELS,dependencies,file,restore,material,LOCK,path,
                             sha,save,commit,threadpool_limits,pace,BLOCK,G,groups)
from universe_infer import C,inputs

OUTPUT=X/'locked.npz'
def dep():return [sha(file(t)) for t in ARMS]+[sha(LOCK)]
def dest(i):return C/f'markets_{i:04}.npy'

@torch.inference_mode()
def rank(verify):
    if OUTPUT.exists() and not verify:
        assert np.load(OUTPUT)['proof'].tolist()==dep()
        return
    t=time.perf_counter()
    z=np.load(LOCK)
    assert z['source'].tolist()==inputs()
    x,v=material()
    proof=dependencies()
    nets=[restore(tag,x,v,proof)[0] for tag in ARMS]
    codes=[net.codes(x) for net in nets]
    torch.testing.assert_close(codes[0][:,1:],torch.zeros_like(codes[0][:,1:]))
    q=z['q']
    np.testing.assert_array_equal(q,groups()['train'])
    arrays=[];hashes=[]
    for j,dig in enumerate(z['hashes']):
        if verify and j not in (0,32,106,159):continue
        sl=slice(j*BLOCK,(j+1)*BLOCK)
        assert sha(path(j))==dig
        p=torch.from_numpy(np.load(path(j))[1]).cuda()
        step=[]
        for net,c in zip(nets,codes):
            delta=net.score(v[q[sl]],c)
            if j==0:
                torch.testing.assert_close(delta[:1],net.score(v[q[sl][:1]],c),atol=.0001,rtol=.0001)
            step.append((p+delta).log_softmax(1))
        r=torch.stack(step)
        assert r.shape==(len(ARMS),len(p),G) and torch.isfinite(r).all()
        torch.testing.assert_close(r.exp().sum(2),torch.ones_like(r[:,:,0]),rtol=.00005,atol=.00001)
        top=r.topk(300,dim=2).indices.cpu().numpy().astype('u2')
        f=dest(j)
        if f.exists():np.testing.assert_allclose(np.load(f),r.cpu().numpy(),atol=.0001,rtol=.00001)
        else:
            assert not verify
            tmp=f.with_suffix('.tmp.npy')
            np.save(tmp,r.cpu().numpy(),allow_pickle=False)
            tmp.rename(f)
        if verify:
            locked=np.load(OUTPUT)
            assert dep()==locked['proof'].tolist() and locked['hashes'][j]==sha(f)
            np.testing.assert_array_equal(locked['items'][1:,sl],top)
        else:
            arrays.append(top)
            hashes.append(sha(f))
        if j%32==0:
            print(j,round(time.perf_counter()-t,1),flush=True)
            pace()
    if not verify:
        panels=np.concatenate([z['items'][1:],np.concatenate(arrays,axis=1)],axis=0)
        save(OUTPUT,q=q,items=panels,hashes=hashes,proof=dep(),commit=commit(),seconds=time.perf_counter()-t,
             peak=torch.cuda.max_memory_allocated()/2**20)
    print('event lists locked',len(q),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):rank('--verify' in sys.argv)

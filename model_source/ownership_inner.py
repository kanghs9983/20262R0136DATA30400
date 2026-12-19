"""Train the purchase locator with two folds excluded for role estimation.
Outer d never enters the nested slates. Additionally remove all split j
purchases on both sides of the locator's contrastive classification."""
import os,time,sys
import numpy as np
import torch
from partition_train import D,MAP,GPU,MODEL,sha,commit,save,design,pace,leaders,folds,recover,Locator,learn,threadpool_limits

NEST=D/'nested.npz'
def path(d,j):return D/f'purchase_{d}_{j}.pt'
def fit(verify):
    torch.use_deterministic_algorithms(True)
    a,x,c=recover()
    g,f,tr,b,_=design()
    sign=[sha(p) for p in (MODEL,MAP,GPU)]
    weights=[];times=[];out={}
    measure=0.
    for tag,q,p,k,s in folds():
        if not tag.isnumeric():break
        d=int(tag)
        ix=a[tag+'_at']
        w=a[tag+'_first']
        idx=leaders(p,k,s)
        u=np.take_along_axis(s,idx,1)
        assert np.array_equal(q,a[tag+'_row']) and np.array_equal(w,np.take_along_axis(p,idx,1))
        assert np.array_equal(w,a['keys'][ix]%50000)
        assert not np.isin(np.r_[g[q],w.ravel()],g[tr[b[tr]==d]]).any()
        y=(w==g[q,None])
        result=np.full(w.shape,np.nan,'f')
        for j in sorted(set(b[tr])-{d}):
            ev=b[q]==j
            drop=g[tr[b[tr]==j]]
            allowed=~np.isin(w[~ev],drop)
            train=np.flatnonzero(~ev)[allowed.any(1)]
            allowed=allowed[allowed.any(1)]
            assert not np.isin(np.r_[g[q[train]],w[train][allowed]],drop).any()
            assert np.array_equal(np.sort(q[ev]),np.repeat(tr[b[tr]==j],2))
            torch.manual_seed(621+d)
            m=Locator('directed').cuda()
            dst=path(d,j)
            if not dst.exists():
                assert not verify
                t=time.perf_counter()
                history=learn(m,x,c,ix[train],u[train],y[train],allowed)
                temp=dst.with_suffix('.part')
                torch.save(dict(weights=m.state_dict(),proof=sign,d=d,j=int(j),seconds=time.perf_counter()-t,
                                loss=history.tolist()),temp)
                temp.rename(dst)
            data=torch.load(dst,weights_only=True,map_location='cuda')
            assert (data['proof'],data['d'],data['j'])==(sign,d,j)
            m.load_state_dict(data['weights'])
            weights.append(sha(dst));times.append(data['seconds'])
            start=time.perf_counter()
            with torch.no_grad():
                for rows in np.array_split(np.flatnonzero(ev),10):
                    idx=torch.as_tensor(ix[rows],device='cuda',dtype=torch.long)
                    result[rows]=m(x[idx],c[idx])[0].cpu().numpy()
            measure+=time.perf_counter()-start
            print(d,j,len(train),round(data['seconds'],2),flush=True)
        assert np.isfinite(result).all()
        out[tag]=result
        if not verify:pace()
    out.update(proof=sign,files=weights,train=times)
    if NEST.exists():
        old=np.load(NEST)
        for k,v in out.items():np.testing.assert_array_equal(v,old[k])
    else:
        assert not verify
        save(NEST,**out,apply=measure,peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
    print('ready',sha(NEST)[:16],sum(times),flush=True)
if __name__=='__main__':
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.set_num_threads(2)
    with threadpool_limits(2):fit('--verify' in sys.argv)

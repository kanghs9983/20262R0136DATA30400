"""C26. Measure availability in a market that never saw the memory bank.
Only sorted pre-reference weights go to the null randomization worker."""
import time
import numpy as np
from whole_route import source
from whole_nested import memory
from universe_event_rank import dest,OUTPUT,dep,sha,save,commit,threadpool_limits,BLOCK,X
from outside_packet import V,design,slate

D=X/'chance'
D.mkdir(exist_ok=True)
PACK=D/'weights.npy'
MAP=D/'panel.npz'
BACK=D/'null.npz'
SIZE=128

def banks():
    g,_,tr,b,h=design()
    sources=[OUTPUT]
    memory_masks=np.zeros((2,5,8,50000),bool)
    for vi,v in enumerate(V):
        for i in range(5):
            for u in range(8):
                if i==u//2:continue
                path=source(v,u) if i==4 else memory(i,u,v)
                sources.append(path)
                ix=np.load(path)['bank']
                if i<4:assert not np.isin(g[ix],g[tr[b[tr]==i]]).any()
                m=memory_masks[vi,i,u]
                m[g[ix]]=True
                assert m.sum()==len(ix) and m.sum() in ([8159,8160] if i<4 else [10079,10080])
    return memory_masks,[sha(p) for p in sources]

def build():
    tic=time.perf_counter()
    a=np.load(OUTPUT)
    assert a['proof'].tolist()==dep()
    g,_,tr,b,h=design()
    tables,proof=banks()
    np.testing.assert_array_equal(a['q'],tr)
    for v,name in enumerate(V):
        r=np.arange(len(tr))+v*len(tr)
        z=np.load(slate('race'))
        np.testing.assert_array_equal(z['k'][r],tables[v,4,h[tr,None],z['p'][r]])
    if MAP.exists():
        assert np.load(MAP)['source'].tolist()==proof and sha(PACK)==np.load(MAP)['packet']
        return
    out=np.full((2,5,len(tr),4),np.nan,'d')
    values=[]
    all_top=a['items'][-1,:,:SIZE]
    for j,digest in enumerate(a['hashes']):
        assert sha(dest(j))==digest
        sl=slice(j*BLOCK,(j+1)*BLOCK)
        P=np.exp(np.load(dest(j),mmap_mode='r')[-1].astype('d'))
        P/=P.sum(1,keepdims=True)
        top=all_top[sl].astype('i')
        wt=np.take_along_axis(P,top,1)
        assert (np.diff(wt,axis=1)<=1.e-10).all()
        # Tail is approximated by its first two moments only for simulation.
        P[np.arange(len(wt))[:,None],top]=0
        values.append(np.c_[wt,P.sum(1),np.square(P).sum(1)])
        for vi in range(2):
            for i in range(5):
                mask=tables[vi,i,h[tr[sl]]]
                hit=np.take_along_axis(mask,top,1)
                n=mask.sum(1)
                tail=(P*mask).sum(1)
                inner=(wt*hit).sum(1)
                out[vi,i,sl]=np.c_[n,inner+tail,inner,tail]
        if j%40==0:print('block',j,flush=True)
    w=np.vstack(values)
    np.testing.assert_allclose(w[:,:-1].sum(1),1.)
    # Reorder unrelated rows and round weights. No actual mask, frequency
    # for a specific row, assignment, label, identifier or outcome leaves.
    order=np.random.default_rng().permutation(len(tr))
    packet=w[order].astype('f4')
    assert not PACK.exists() and np.isfinite(out).all() and (packet>=0).all()
    np.save(PACK,packet,allow_pickle=False)
    save(MAP,q=tr,x=out,restore=order.argsort(),source=proof,packet=sha(PACK),
         commit=commit(),seconds=time.perf_counter()-tic)
    print('chance ready',packet.shape,sha(PACK)[:16],flush=True)

if __name__=='__main__':
    with threadpool_limits(2):build()

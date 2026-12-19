"""Anonymous order statistics for the fixed, pre-training sampling law."""
import time
import numpy as np
from frontier_market import F,table,sha,save,commit,dest,BLOCK,threadpool_limits,OUTPUT,GALLERY
SEND=F/'gaps.npy'
META=F/'ranks.npz'
GPU=F/'sensitivity.npz'
def proof():return [sha(OUTPUT),sha(GALLERY/'gallery.npz')]
def pack():
    t=time.perf_counter()
    if META.exists():
        assert np.load(META)['packet']==sha(SEND)
        return
    a,q,p,ok=table()
    weights=[]
    for j,h in enumerate(a['hashes']):
        path=dest(j)
        assert sha(path)==h
        item=p[j*BLOCK:(j+1)*BLOCK]
        score=np.load(path,mmap_mode='r')[-1]
        weights.append(score[np.arange(len(item))[:,None],item])
    raw=np.vstack(weights)
    values=np.where(ok,raw,-np.inf)
    order=np.argsort(-values,1,kind='stable')
    x=np.take_along_axis(values,order,1)
    gap=np.rint((x-x[:,9:10])*256).clip(-32767,32767)
    gap[~np.isfinite(x)]=-32768
    assert (gap[:,9]==0).all() and (np.diff(gap,axis=1)<=0).all()
    shuffle=np.random.default_rng().permutation(len(q))
    assert not SEND.exists()
    np.save(SEND,gap[shuffle].astype('i2'),allow_pickle=False)
    save(META,restore=shuffle.argsort(),index=order.argsort(1).astype('u2'),packet=sha(SEND),
        proof=proof(),seconds=time.perf_counter()-t,commit=commit())
    print('packed',len(q),flush=True)
if __name__=='__main__':
    with threadpool_limits(2):pack()

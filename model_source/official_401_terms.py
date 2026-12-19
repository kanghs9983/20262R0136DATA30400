"""Score only nominated item/word pairs, with a 64-query word membership bitmap."""
import time,numpy as np
from scipy import sparse as sp
from absent_terms import Emissions,OUT as TERM
from release_clock import DIR,DEST,ROOT,stack

OUT=ROOT/'v401_official'
OUT.mkdir(exist_ok=True)
def bitmap(model,idx,p):
    q=model.q[idx].tocsr()
    block=np.zeros(q.shape[1],dtype=np.uint64)
    out=np.empty((*p.shape,2),'d')
    for i in range(0,len(p),64):
        sl=slice(i,i+64)
        a=p[sl].ravel()
        x=q[sl]
        powers=np.left_shift(np.uint64(1),np.arange(x.shape[0],dtype=np.uint64))
        np.bitwise_or.at(block,x.indices,np.repeat(powers,np.diff(x.indptr)))
        for n,mat in enumerate([model.loss,model.gain]):
            m=mat[a]
            sizes=np.diff(m.indptr)
            active=block[m.indices]&np.repeat(powers,sizes.reshape(-1,p.shape[1]).sum(1))
            owners=np.repeat(np.arange(len(a),dtype='i'),sizes)
            val=np.bincount(owners,weights=m.data*(active!=0),minlength=len(a))
            out[sl,:,1-n]=val.reshape(p[sl].shape)
        block[x.indices]=0
    out[:,:,1]=-np.maximum(0.,model.mass[p]-out[:,:,1])
    return out/model.norm[p][:,:,None]

def run():
    dst=OUT/'terms.npz'
    if dst.exists():return
    t=time.perf_counter()
    model=Emissions()
    hist=np.load(TERM/'slate.npz')
    sample=np.r_[0:71,790:819,4780:4800]
    np.testing.assert_array_equal(bitmap(model,hist['q'][sample],hist['p'][sample]),hist['x'][sample])
    print('term parity',len(sample),flush=True)
    mem=np.load(DIR/'memory.npz')
    ids=mem['qids'];q=np.arange(len(ids))
    model.q=sp.load_npz(DIR/'counts.npz')
    model.q.data.fill(1.)
    m=np.load(DEST/'market.npz')
    assert model.q.shape==(len(ids),model.loss.shape[1]) and np.array_equal(ids,m['qids'])
    v=stack(DEST/'evidence',384,ids)
    p=np.column_stack([m['p'],v['pool']])
    x=bitmap(model,q,p)
    np.testing.assert_array_equal(model(p[:12],q[:12]),x[:12])
    np.savez(dst,qids=ids,p=p,x=x)
    print('term scores',p.shape,round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':run()

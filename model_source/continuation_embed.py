"""Encode only the unobserved suffixes of individual training witnesses.
All segments share the verified 92-token encoder. No review concatenation
or cross-product pooling. The prefix is taken from the existing cache."""
import time
import numpy as np
from bridge_embed import D as BRIDGE,R,save,verify,REV,NAME,threadpool_limits
from scope_data import D as INDEX,unpack,design,sha,verified
from deep_train import commit

D=R/'continuation'
D.mkdir(exist_ok=True)
CHUNK=1024
def path(start):return D/f'part{start:05}.npz'
def lineage():
    return [sha(INDEX/'review.npz'),sha(BRIDGE/'tokens.npz'),REV]

def plan():
    _,_,tr,_,_=design()
    assert len(tr)==7679
    a=np.load(BRIDGE/'tokens.npz')
    assert str(a['revision'])==REV
    prefix=a['x']
    ptr,tok=unpack('review')
    original=(tr[:,None]*5+np.arange(5)).ravel()
    length=np.diff(ptr)[original]
    tail=(length-92).clip(min=0)
    owner=np.repeat(np.arange(len(original)),(tail+91)//92)
    window=np.zeros((len(owner),96),'i')
    index=0
    for j,row in enumerate(original):
        t=tok[ptr[row]:ptr[row+1]]
        old=prefix[row,3:]
        assert np.array_equal(old[old>103],t[:92])
        for start in range(92,len(t),92):
            assert owner[index]==j
            seq=t[start:start+92]
            window[index,:3]=prefix[row,:3]
            window[index,3:3+len(seq)]=seq
            window[index,3+len(seq)]=102
            index+=1
    assert len(owner)==index==22187 and (window[:,3:]>103).sum()==tail.sum()
    n=(window!=0).sum(1)
    assert n.min()>=5 and n.max()==96
    return tr,owner,window,n,n.argsort(kind='stable')

def load():
    tr,owner,_,n,order=plan()
    proof=lineage()
    x=np.empty((len(owner),1024),'f')
    sec=peak=0
    for j in range(0,len(order),CHUNK):
        a=np.load(path(j))
        rows=order[j:j+CHUNK]
        assert a['proof'].tolist()==proof and np.array_equal(rows,a['rows'])
        assert np.array_equal(a['length'],n[rows])
        x[rows]=a['x']
        sec+=float(a['seconds'])
        peak=max(peak,float(a['peak']))
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=.001)
    return tr,owner,n-4,x,sec,peak

def run():
    import torch
    from torch.nn.functional import normalize
    import e5_v1_index as v1
    verified()
    folder=verify()
    assert NAME=='intfloat/e5-large' and REV=='4dc6d853a804b9c8886ede6dda8a073b7dc08a81'
    tr,owner,w,n,order=plan()
    proof=lineage()
    net=None
    for j in range(0,len(order),CHUNK):
        dst=path(j)
        rows=order[j:j+CHUNK]
        if dst.exists():
            a=np.load(dst)
            assert a['proof'].tolist()==proof and np.array_equal(rows,a['rows'])
            continue
        if net is None:
            net=v1.model(folder)
            torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        batch=min(192,4096//int(n[rows[-1]]))
        buf=[]
        with torch.inference_mode():
            for i in range(0,len(rows),batch):
                selected=rows[i:i+batch]
                ids=torch.tensor(w[selected,:n[selected[-1]]],device='cuda')
                mask=ids.ne(0)
                h=net(input_ids=ids,attention_mask=mask.long()).last_hidden_state
                y=normalize((h.float()*mask.unsqueeze(2)).sum(1)/mask.sum(1,keepdim=True))
                buf.append(y.half().cpu().numpy())
        x=np.vstack(buf)
        np.testing.assert_allclose(np.linalg.norm(x.astype('f'),axis=1),1,atol=.001)
        save(dst,rows=rows,x=x,length=n[rows],proof=proof,seconds=time.perf_counter()-start,
             peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
        if j%4096==0:print('suffixes',j+len(rows),'of',len(order),flush=True)
        v1.pace()
    *_,secs,peak=load()
    print('verified seconds/peak',round(secs,1),round(peak,1))

if __name__=='__main__':
    with threadpool_limits(2):run()

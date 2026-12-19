"""Select confusion pairs without the vote that will arbitrate them.
Transfer only shuffled ranks; fit nothing outside the local workspace."""
import time
import numpy as np
from revelation_packet import D,ROOT,LOCAL,INDEX,proof,design,sha,commit,save,threadpool_limits
from basket_table import MODEL,manifest,BLOCK,ROOT as B

MAP=ROOT/'excluded_ballots.npz'
SEND=D/'positions.npy'
RETURN=D/'opponents.npz'
def source():return [sha(u) for u in [LOCAL,INDEX,MODEL,manifest('train')]]
def pack():
    if MAP.exists():
        v=np.load(MAP)
        assert v['source'].tolist()==source() and v['packet']==sha(SEND)
        return
    t=time.perf_counter()
    slots=np.load(LOCAL)
    assert slots['inputs'].tolist()==proof()
    z=np.load(INDEX)
    a=np.load(manifest('train'))
    np.testing.assert_array_equal(a['q'],z['q'])
    p=z['p']
    n,w=p.shape
    x=np.empty((n,w,5),'f2')
    for j,key in enumerate(a['sha']):
        ix=np.arange(j*BLOCK,min(n,(j+1)*BLOCK))
        data=np.load(B/f'single_{j}.npz')
        assert data['model']==sha(MODEL) and key==data['cache']
        x[ix]=data['x'].transpose(0,2,1)[np.arange(len(ix))[:,None],p[ix]]
    live=slots['live'];seq=slots['seq']
    # Two outer routes have identical menus. Compute the same memberships once.
    _,_,tr,b,_=design()
    width=2*int((b[tr]==0).sum())
    assert np.array_equal(live[-width:],live[-2*width:-width])
    assert np.array_equal(seq[-width:],seq[-2*width:-width])
    live,seq=live[:-width],seq[:-width]
    rng=np.random.default_rng()
    old=x[seq]
    n=len(seq)
    voter=rng.random((n,5)).argsort(1)
    item=rng.random((n,w),dtype='f').argsort(1)
    case=rng.permutation(n)
    scores=np.take_along_axis(old,voter[:,None,:],axis=2)
    rank=np.empty_like(old,dtype='i2')
    for j in range(0,n,256):
        sl=slice(j,j+256)
        block=np.where(live[sl,:,None],scores[sl],-np.inf)
        # Lower-bound ranks give tied observations identical positions.
        ix=np.argsort(-block,axis=1,kind='stable')
        v=np.take_along_axis(block,ix,1)
        starts=np.concatenate([np.ones_like(v[:,:1],dtype=bool),v[:,1:]!=v[:,:-1]],1)
        place=np.maximum.accumulate(np.where(starts,np.arange(w)[None,:,None],0),axis=1)
        rank[sl]=np.take_along_axis(place,ix.argsort(1),1)
    packet=np.rint(16*np.log1p(rank.astype('f'))).astype('u1')
    assert packet.max()<128
    packet[~live]=255
    packet=np.take_along_axis(packet,item[:,:,None],1)[case]
    assert not SEND.exists()
    np.save(SEND,packet,allow_pickle=False)
    save(MAP,reverse=case.argsort(),voter=voter.argsort(1),item=item.astype('u2'),width=width,packet=sha(SEND),
         source=source(),seconds=time.perf_counter()-t,commit=commit())
    print('ready',packet.shape,flush=True)

if __name__=='__main__':
    with threadpool_limits(2):pack()

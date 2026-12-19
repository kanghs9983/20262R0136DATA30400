"""Local, reference-safe partition of the complete universe into old and new
cold competitors. Keep the ten scores of each role. No keys leave the join."""
import sys,time
import numpy as np
from universe_infer import D as HOME,LOCK,path,BLOCK,inputs,sha,save,commit,threadpool_limits
from universe_audit import JOINT,PRIOR,V,slate,design,read
from whole_route import source
from token_links import base
from marginal_choice import place
from scipy.special import logsumexp

D=HOME/'outside'
D.mkdir(exist_ok=True)
JOIN=D/'local.npz'
SEND=D/'opportunity.npy'
REPLY=D/'stable.npz'
DEST=D/'locked.npz'
REPORT=D/'report.json'
NAMES=['race','link']
def proof():
    return [sha(LOCK),sha(JOINT),*[sha(slate(n)) for n in NAMES],
            *[sha(base.dest(n)) for n in NAMES],*[sha(source(v,u)) for v in V for u in range(8)]]

def main(join=JOIN,send=SEND,*,events=False):
    checkpoint,part,fields,branches=LOCK,path,proof(),2
    if events:
        from universe_event_rank import OUTPUT,dest,dep
        checkpoint,part,branches=OUTPUT,dest,3
        fields=fields+[sha(OUTPUT)]
        assert np.load(OUTPUT)['proof'].tolist()==dep()
    if join.exists():
        assert np.load(join)['proof'].tolist()==fields and np.load(join)['packet']==sha(send)
        return
    t=time.perf_counter()
    z=np.load(checkpoint)
    assert np.load(LOCK)['source'].tolist()==inputs() and sha(JOINT)==read(PRIOR)['sha']
    joint=np.load(JOINT)
    g,_,tr,b,h=design()
    q=joint['q']
    np.testing.assert_array_equal(q,np.tile(tr,2))
    np.testing.assert_array_equal(z['q'],tr)
    items,live,prob={}, {}, {}
    for n in NAMES:
        a=np.load(slate(n))
        o=np.load(base.dest(n))
        assert sha(base.dest(n))==read(base.REPORT)[n]['sha']
        np.testing.assert_array_equal(q,a['q'])
        p,k,s=a['p'],a['k'],o['values'][0]
        items[n]=p
        live[n]=~k
        scores=np.where(k,-np.inf,s)
        j=np.argsort(-scores,1,kind='stable')[:,:10]
        np.testing.assert_array_equal(np.take_along_axis(p,j,1),joint[n+'_cold'])
        prob[n]=np.take_along_axis(scores,j,1)-logsumexp(scores,1,keepdims=True)
        old=place(joint[n+'_warm'][-1],joint[n+'_cold'],o['active'],joint[n+'_count'][-1])
        np.testing.assert_array_equal(old,joint[n+'_pred'][-1])
    np.testing.assert_array_equal(np.sort(items['race'],1),np.sort(items['link'],1))
    known={}
    for v in V:
        maps=[]
        for u in range(8):
            mask=np.zeros(50000,bool)
            mask[g[np.load(source(v,u))['bank']]]=True
            maps.append(mask)
        known[v]=np.stack(maps)
    inside=np.full((branches,len(q)),np.nan,dtype='f')
    outside=np.full((branches,len(q),10),np.nan,dtype='f')
    additions=np.empty((branches,len(q),10),dtype='i')
    hashes=z['hashes']
    for j,digest in enumerate(hashes):
        chunk=part(j)
        assert sha(chunk)==digest
        a=np.load(chunk)
        cols=np.arange(a.shape[1])
        for vi,v in enumerate(V):
            ix=vi*len(tr)+j*BLOCK+cols
            p=items['race'][ix]
            k=known[v][h[q[ix]]]
            assert np.array_equal(np.take_along_axis(k,p,1),~live['race'][ix])
            raw=np.where(k[None],-np.inf,a)
            inside[:,ix]=logsumexp(raw[:,cols[:,None],p],2)
            raw[:,cols[:,None],p]=-np.inf
            candidates=np.argpartition(-raw,10,axis=2)[:,:,:10]
            scores=np.take_along_axis(raw,candidates,2)
            loc=np.argsort(-scores,axis=2,kind='stable')
            outside[:,ix]=np.take_along_axis(scores,loc,axis=2)
            additions[:,ix]=np.take_along_axis(candidates,loc,axis=2)
    assert np.isfinite(inside).all() and np.isfinite(outside).all()
    assert not (additions[:,:,:,None]==items['race'][None,:,None,:]).any()
    # Anonymous row = ten inside log shares and ten external log shares.
    # Subtracting the retained mass cancels the unknown cold prior.
    union=np.stack([np.concatenate([np.broadcast_to(prob[n],outside.shape),
                    outside-inside[:,:,None]],2) for n in NAMES])
    matrix=union.reshape(-1,20)
    assert np.isfinite(matrix).all() and (np.diff(union.reshape(-1,2,10),axis=2)<=0).all()
    order=np.random.default_rng().permutation(len(matrix))
    hidden=np.rint(matrix[order]*1024.)
    assert abs(hidden).max()<2**31 and not send.exists()
    np.save(send,hidden.astype('i4'),allow_pickle=False)
    save(join,q=q,ids=additions,restore=order.argsort(),proof=fields,packet=sha(send),
         seconds=time.perf_counter()-t,commit=commit())
    print('packet ready',matrix.shape,sha(send)[:16],flush=True)
if __name__=='__main__':
    with threadpool_limits(2):main()

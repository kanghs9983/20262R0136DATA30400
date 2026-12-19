"""Select the entire set of ten by the adjusted utility for each possible
reference count. Keep the ordering of non-reference entries unchanged."""
import time,sys
import numpy as np
from foreign_fit import (D,MAP,LOCK,RESULT,TRANSFER,sha,commit,TAGS,design,
                          threadpool_limits,save)
from marginal_panel import file,inputs,checkpoint,slate,ROUTES
from marginal_choice import place
from token_links import base,read
from tail_result import run

OUT=D/'choices.npz'
CMD='python foreign_packet.py; Colab foreign_integral.py on anonymized unordered rows; python foreign_fit.py; python foreign_select.py'
def select(n,q,v,temp,*,fixed=False):
    a=np.load(file(n))
    assert a['proof'].tolist()==inputs(n)
    assert sha(base.dest(n))==read(base.REPORT)[n]['sha']
    o=np.load(base.dest(n))
    panel=np.load(slate(n))
    assert all(np.array_equal(q,z['q']) for z in (a,o,panel))
    w=a['w']
    assert np.array_equal(v[n+'_items'],w)
    p,k=panel['p'],panel['k']
    cold=np.take_along_axis(p,np.argsort(-np.where(k,-np.inf,o['values'][0]),axis=1,kind='stable')[:,:10],1)
    # Restored warm logit ladder after the original admission step.
    score=v[n+'_first'].astype('d')*temp[:,None]+a['wx']
    assert np.max(np.diff(score,axis=1))<.00001
    vals=[];sizes=[];picks=[]
    for j,delta in enumerate([np.zeros_like(score),*v[n]]):
        changed=score+delta
        idx=np.argsort(-changed,1,kind='stable') if j else np.broadcast_to(np.arange(10),score.shape)
        after=np.take_along_axis(w,idx,1)
        bids=a['odds']+(np.take_along_axis(changed,idx,1)-score)
        # Enumerate all allocations as a unit; the ten marginal odds need
        # not remain monotone after the first ten products are reordered.
        best=o['active'].sum(1) if fixed else np.c_[np.zeros(len(q)),bids.cumsum(1)].argmax(1)
        picks.append(place(after,cold,o['active'],best))
        sizes.append(best)
        vals.append(after)
    pred=np.stack(picks)
    np.testing.assert_array_equal(pred[0],o['pred'][0])
    if fixed:
        assert (pred[:,~o['active']]==pred[0,~o['active']]).all()
    return pred,np.stack(sizes),np.stack(vals),cold

def assemble(verify):
    t=time.perf_counter()
    _,_,tr,b,_=design()
    q=np.tile(tr,2)
    v=np.load(LOCK)
    assert v['source'].tolist()==[sha(RESULT),sha(MAP)]
    temp=np.array([float(np.load(checkpoint(i))['temp'].item()) for i in range(4)])[b[q]]
    info={}
    for n in ROUTES:
        for key,x in zip(('pred','count','warm','cold'),select(n,q,v,temp)):
            info[n+'_'+key]=x
    info.update(q=q,tags=TAGS,result=sha(RESULT),packet=sha(TRANSFER),sig=sha(LOCK))
    if OUT.exists():
        old=np.load(OUT)
        for key,val in info.items():np.testing.assert_array_equal(old[key],val)
    else:
        assert not verify
        save(OUT,**info,commit=commit(),fit=v['fit'],apply=float(v['apply'])+time.perf_counter()-t)

if __name__=='__main__':
    with threadpool_limits(2):
        check='--verify' in sys.argv
        assemble(check)
        run(check,OUT=OUT,PACK=TRANSFER,MAP=MAP,GPU=RESULT,TAGS=TAGS,CMD=CMD,
            REPORT=D/'result.json',prefix='foreign_pair_')

"""Restore reciprocal eligibility. Do not tune on historical outcomes.
A trade needs two direct readings, every archive head and the calibrated
posterior, and cannot displace an already accepted change. Match at most
one offer across reference status. Neither gold nor view names set a rule.
"""
import time,sys
import numpy as np
from threadpoolctl import threadpool_limits
from v522_benchmark import OUT,ROOT,LOCAL,VIEWS,champion,record,ranks,difference
from fusion_benchmark import prior
from type_protection import transitions
from choice_fusion import lookup
from joint_ballot import support,T
from slate_likelihood import lookup as sorted_lookup
CMD='python joint_ballot.py && python two_way_choice.py'

def bid(a,locked,k,head,evidence):
    # Candidate set is the entire measured v435 shortlist, never a
    # destination chosen after evaluating previous failures.
    def diff(x):
        c=lookup(a[:,5:],head,x)
        return x[:,None,:]-c[:,:,None]
    bound=np.minimum.reduce([diff(x) for x in evidence])
    cross=k[a[:,5:]][:,:,None]!=k[head][:,None,:]
    inside=(head[:,:,None]==a[:,None,:]).any(2)
    legal=cross&~inside[:,None,:]&~locked[:,5:,None]&np.isfinite(bound)
    joint=legal&(bound>0)
    # Largest guaranteed increase in posterior mass per changed query.
    value=np.exp(evidence[-1][:,None,:])*(-np.expm1(-np.where(joint,bound,0.)))
    out=a.copy()
    i=np.flatnonzero((value>0).any((1,2)))
    j,h=np.divmod(value[i].reshape(len(i),5*head.shape[1]).argmax(1),head.shape[1])
    out[i,j+5]=head[i,h]
    assert (out[:,:5]==a[:,:5]).all() and (out[locked]==a[locked]).all()
    assert (np.diff(np.sort(out,1),axis=1)>0).all()
    assert (k[out[out!=a]]!=k[a[out!=a]]).all()
    return out,dict(available=int(legal.any((1,2)).sum()),offered=len(i))

def inputs(v,i,ids):
    f=support(v,ids,i)
    z=np.load(T/'held.npz')
    sl=slice(i*4000,(i+1)*4000)
    head=np.take_along_axis(z['p'][sl],z['idx'][sl],1)
    x,l,r=prior(v,ids)
    obs=[lookup(head,x,w) for w in (l,r)]
    obs.append(sorted_lookup(head,f['u'],f['y']))
    return head,[np.log(np.where(z>0,z,np.nan)) for z in obs]

def run():
    key='v557_reciprocal'
    if (OUT/(key+'.json')).exists():return
    ids,g,a,_=champion()
    pred={};detail={}
    start=time.perf_counter()
    for i,v in enumerate(VIEWS):
        b=np.load(OUT/'v555_ballot.npz')[v]
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        head,x=inputs(v,i,ids)
        pred[v],d=bid(b,b!=a[v],k,head,x)
        detail[v]=dict(**d,vs555=difference(ranks(pred[v],g),ranks(b,g)),
                       trades=transitions(g,k,b,pred[v]))
    record(key,pred,CMD,'Direct bidirectional status exchanges on the same reader slate under unanimous original and updated odds',
           dict(seconds=time.perf_counter()-start,scope='cached conditional logits'),detail)
    print(detail,flush=True)

def check():
    a=np.tile(np.arange(10),(5,1))
    k=np.zeros(15,bool);k[10]=True;k[11]=True;k[9]=True
    p=np.tile(np.arange(13),(5,1))
    score=np.zeros(p.shape)
    score[[0,1,2,3],10]=1.
    score[4,12]=2.
    locked=np.zeros_like(a,bool);locked[1,5:]=True
    veto=score.copy();veto[2,10]=-2.;veto[3,10]=np.nan
    b,_=bid(a,locked,k,p,[veto,score])
    assert b[0,5]==10 and b[4,9]==12 and np.array_equal(a[1:4],b[1:4])
    assert np.array_equal(a,bid(a,locked,k,p,[score*0])[0])
    print('both directions, slot lock, veto, missing data and no changes verified')
if __name__=='__main__':
    with threadpool_limits(2):
        check()
        if '--check' not in sys.argv:run()

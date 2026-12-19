"""v307 common decision rules for official slates and validation replay."""
import numpy as np
from fusion_benchmark import DIR as FIT
from local_postings import N
from paired_market import gather,market
from audit_abstention import route
from audit_slate import calibrate
from conditional_replay import replay
from audit_stable_core import retain
from audit_transport import stable

def weights():
    a,b=[np.load(FIT/f'{k}.npz')['score'] for k in ('control','late')]
    p=np.load(FIT/'panel.npz')['pool'][N:]
    w,_=calibrate(a,b,p)
    x,y=[np.load(FIT/'depth'/f'{k}.npz') for k in ('control','late')]
    v,_=calibrate(x['score'],y['score'],x['pool'])
    return {64:float(w[1]),112:float(v[1])}

def cold(c,params,span,dense,fixed,known,data,w,increment=None):
    pool=data['pool']
    assert np.array_equal(c['items'],pool[:,64:])
    assert np.array_equal(c['anchor'][:,:5],fixed[:,:5])
    other=dict(c)
    other['x']=c['x'].copy()
    eq=c['items'][:,:,None]==dense[:,None,:]
    found=eq.any(2)
    other['x'][:,:,13]=-np.log1p(np.where(found,eq.argmax(2),300))
    other['x'][:,:,14]=found
    prefix=pool[:,:64]
    seen=(c['items'][:,:,None]==prefix[:,None,:]).any(2)
    valid=c['valid']&~c['known']&(data['pos'][:,64:].min(2)<300)
    ext=np.column_stack([prefix,np.where(valid&~seen,c['items'],-1)])
    pred=[]
    for width,expand in [(64,False),(64,True),(112,True)]:
        measured=ext if expand else prefix
        delta=(data[f'late{width}']-data[f'control{width}'])*w[width]
        if increment is not None:
            delta=delta+increment
        changes=gather(c['items'],measured,delta[:,:measured.shape[1]])
        adjust=span+np.nan_to_num(changes)
        direct=replay(c,params,adjust)
        alt=replay(other,params,adjust)
        mask=known[fixed]|known[direct]|known[alt]
        lock=((direct!=fixed)&mask).any(1)|((alt!=fixed)&mask).any(1)
        y,_=retain(fixed,direct,alt)
        def scored(a,b):
            moved=~(a[:,:,None]==b[:,None,:]).any(2)
            observed=(a[:,:,None]==measured[:,None,:]).any(2)
            return (~moved|observed).all(1)
        use=~lock&scored(y,fixed)&scored(fixed,y)
        pred.append(np.where(use[:,None],y,fixed))
    result,agreed=stable(*pred)
    return result,agreed,pred

def warm(fixed,known,heads,rank,odds,bank):
    tree=dict(main=bank['tree'],main_score=bank['tree_score'])
    net=dict(main=bank['neural'],main_score=bank['neural_score'])
    args=fixed,known,heads,rank,odds
    admit,_=route(*args,tree,net,'main',admit_only=True)
    reserve=market(*args,tree['main'],tree['main_score'],True)
    return np.where((admit==fixed).all(1)[:,None],reserve,admit)

def combine(a,known,warm_result,cold_result):
    ref=warm_result!=a
    other=cold_result!=a
    assert not (ref&other).any()
    assert known[a[ref]].all() and known[warm_result[ref]].all()
    assert not known[a[other]].any() and not known[cold_result[other]].any()
    y=np.where(ref,warm_result,cold_result)
    assert (np.diff(np.sort(y,1),axis=1)>0).all() and np.array_equal(y[:,:5],a[:,:5])
    return y

"""Condition the competing decisions on what is actually observed. The memory
model owns the probability of a registered answer and its conditional identity.
Only the distribution conditional on absence is estimated by the event model.
No threshold, quota or reference count is tuned. Test on training OOF first."""
import time,json
import numpy as np
from scipy.special import logsumexp
from lifecycle_decision import reconstruct
from lifecycle_fit import run as fit_event
from link_gate import assemble
from bridge_fit import D as PREV,BASE,sha,save,threadpool_limits,torch
from bridge_eval import assess
from bridge_embed import R
from link_end import run as cross
D=R/'oof_race'
D.mkdir(exist_ok=True)
REPLAY='python lifecycle_decision.py && python link_gate.py && python link_end.py && python race_joint.py'

def fuse(a,b,k):
    z=a.astype('d').copy()
    active=(~k).any(1)
    delta=logsumexp(np.where(k[active],-np.inf,z[active]),1)-logsumexp(
            np.where(k[active],-np.inf,b[active].astype('d')),1)
    z[active]=np.where(k[active],z[active],b[active].astype('d')+delta[:,None])
    assert np.isfinite(z).all()
    np.testing.assert_allclose(logsumexp(z,1),logsumexp(a.astype('d'),1),atol=1e-6)
    assert np.array_equal(z[k],a[k])
    return z.astype('f')

def assess_route(stage):
    path=D/f'{stage}.json'
    if path.exists():return json.loads(path.read_bytes())
    t=time.perf_counter()
    (rows,p,k,s),memory,_,_=assemble(stage)
    (q,other,flags,prior),life,_,_,_=reconstruct(stage)
    assert np.array_equal(rows,q)
    # The event log retains the raw panel order. The link log stores the
    # decoder order. Align by keys, then verify all scores and memberships.
    ix=np.take_along_axis(other[:,:64].argsort(1),p[:,:64].argsort(1).argsort(1),1)
    assert np.array_equal(np.take_along_axis(other[:,:64],ix,1),p[:,:64])
    assert np.array_equal(np.take_along_axis(flags[:,:64],ix,1),k[:,:64])
    life=np.take_along_axis(life,ix[None],2)
    assert np.array_equal(memory[0],life[0])
    picked=memory[1]
    idx=np.argsort(-picked,1,kind='stable')
    take=lambda x:np.take_along_axis(x[:,:64],idx,1)
    z=np.stack([take(x) for x in (picked,fuse(picked,life[1],k[:,:64]),fuse(picked,life[2],k[:,:64]))])
    items=(q,np.c_[take(p),p[:,64:]],np.c_[take(k),k[:,64:]],z[0])
    assert np.array_equal(items[1],np.load(R/f'linked_memory/slate_{stage}.npz')['p'])
    d,_=assess('race_'+stage,items,z,['marks','scrambled_time','conditional'],time.perf_counter()-t,None,REPLAY)
    d['advance']=bool(min(d[v]['conditional']['net'] for v in ('main','alternate'))>0 and
                      min(x[0] for x in d['intervals']['conditional'].values())>0)
    print(stage,d['intervals']['conditional'],d['advance'],flush=True)
    if d['advance'] and not (D/f'slate_{stage}.npz').exists():
        idx=(-z[-1]).argsort(axis=1,kind='stable')
        save(D/f'slate_{stage}.npz',q=q,p=np.c_[take(items[1]),p[:,64:]],k=np.c_[take(items[2]),k[:,64:]],
             prior=take(z[-1]),panel=sha(BASE/'panel.npz'))
    path.write_text(json.dumps(d,indent=2),encoding='utf8')
    return d

def run():
    if not assess_route('train')['advance']:return
    fit_event(4)
    if assess_route('reserve')['advance']:
        cross(D,'race',REPLAY)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

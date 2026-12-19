"""Fixed reference counts after v555. Exploratory after v561 error attribution.
Compare the same referee with its cross-type moves removed, then allow it
to choose matches anywhere on the shared 300 panel. No labels in decisions.
"""
import time,json
import numpy as np
from threadpoolctl import threadpool_limits
from v522_benchmark import OUT,VIEWS,ROOT,LOCAL,record,ranks,difference,champion
from type_protection import transitions
from projected_slate import match
from slate_likelihood import lookup as sorted_lookup
from joint_ballot import support
from choice_fusion import lookup
CMD='python reference_referee.py && python reference_assignment.py'
T=ROOT/'v558_identity'

def within(b,c,k):
    same=k[b]==k[c]
    out=np.where(same,c,b)
    assert (np.diff(np.sort(out,1),axis=1)>0).all()
    return out

def resolve(a,b,k,f,p,x):
    # A referee trained on disjoint reviews is allowed to adjudicate only
    # if both the old and new item have comparable reference measurements.
    ref=k[p]
    shared=(sorted_lookup(p,f['u'],f['x'])>0)&(sorted_lookup(p,f['u'],f['y'])>0)
    prior=sorted_lookup(p,f['u'],f['z'])
    live=ref&shared&np.isfinite(x)
    old=b[:,5:]
    drop=lookup(old,p,live)>0
    changed=old!=a[:,5:]
    inside=(p[:,:,None]==b[:,None,:]).any(2)
    ok=(drop&~changed)[:,:,None]&(live&~inside)[:,None,:]
    before=lookup(old,p,prior)[:,:,None]
    shift=x[:,None,:]-lookup(old,p,x)[:,:,None]
    gap=prior[:,None,:]-before
    good=ok&(shift>0)&(gap>0)
    benefit=np.where(good,gap*(-np.expm1(-np.where(good,shift,0.))),0.)
    return match(b,p,benefit)

def run():
    ids,g,a,_=champion()
    for arm,key in enumerate(['v562_restricted','v563_assignment']):
        if (OUT/(key+'.json')).exists():continue
        pred={};info={}
        t=time.perf_counter()
        for i,v in enumerate(VIEWS):
            k=np.load(LOCAL/'witness.npz')[v+'_reference']
            b=np.load(OUT/'v555_ballot.npz')[v]
            c=np.load(OUT/'v561_referee.npz')[v]
            if not arm:
                out=within(b,c,k)
            else:
                f=support(v,ids,i)
                z=np.load(T/f'held_{v}.npz')
                beta,bias=np.load(T/'v559_identity.npz')['beta']
                out=resolve(a[v],b,k,f,z['p'],z['logits'][:,:,1]*beta+bias)
            assert (k[out]==k[b]).all() and (out[~k[b]]==b[~k[b]]).all()
            assert np.array_equal(out[:,:5],b[:,:5])
            assert np.array_equal(out[a[v]!=b],b[a[v]!=b])
            pred[v]=out
            info[v]=dict(vs555=difference(ranks(out,g),ranks(b,g)),vs561=difference(ranks(out,g),ranks(c,g)),
                         trades=transitions(g,k,b,out))
        record(key,pred,CMD,['Post-hoc within-reference ablation of verifier trades after v555',
                'Optimize all shared reference pairs preserving v555 changes and each slot type'][arm],
             dict(seconds=time.perf_counter()-t,scope='cached posterior and verification scores only'),info)
if __name__=='__main__':
    with threadpool_limits(2):run()

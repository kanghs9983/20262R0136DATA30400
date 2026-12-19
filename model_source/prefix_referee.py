"""Exploratory decomposition after the unrestricted prefix ablation.

Preserve every slot already settled by the v562 suffix. Two independent
proposal mechanisms can only change slots 1..5. No index-specific selection
within that group. Never promote an item from an occupied slot.
"""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from v522_benchmark import OUT,ROOT,LOCAL,VIEWS,champion,record
from prefix_challenge import incumbent,change
from joint_ballot import support
from slate_likelihood import lookup as mass
from choice_fusion import lookup
CMD='python prefix_challenge.py && python prefix_referee.py'

def early(a,b):
    # Allow only the top offer in the entire slate. Do not recycle a losing
    # proposal when the best available one would touch the protected suffix.
    out=a.copy()
    out[:,:5]=b[:,:5]
    return out

def offer(a,k,f,p,raw):
    # Lift the v562 reference-specific exchange to the opposite half.
    u=f['u']
    scored=(f['x']>0)&(f['y']>0)
    shared=(u<50000)&scored&k[u.clip(max=49999)]
    prob=np.where(shared,f['z'],0.)
    present=(u[:,:,None]==a[:,None,:]).any(2)
    head=a[:,:5]
    before=mass(head,u,prob)
    cost=np.where(before>0,before,np.inf)
    credit=np.where(shared&~present,prob,0.)
    remove=np.argsort(cost,1,kind='stable')
    admit=np.argsort(-credit,1,kind='stable')[:,:5]
    targets=np.take_along_axis(u,admit,1)
    real=targets<50000
    old=np.take_along_axis(head,remove,1)
    x=lookup(old,p,raw)
    y=lookup(np.where(real,targets,-1),p,raw)
    approve=real&np.isfinite(x)&np.isfinite(y)&(y>x)
    approve&=np.take_along_axis(credit,admit,1)>np.take_along_axis(cost,remove,1)
    i,j=np.where(approve)
    out=a.copy()
    out[i,remove[i,j]]=targets[i,j]
    return out

def reconcile(a,b,c):
    # Do not pay two slots for the same incoming item. Never choose
    # between incompatible replacements by consulting observed outcomes.
    conflict=(a!=b)&(a!=c)&(b!=c)
    # A disputed offer cannot suppress a valid offer for another position.
    # Drop those offers before checking for requests for the same product.
    candidate=np.where(conflict,a,np.where(a!=b,b,c))
    duplicate=(candidate[:,None,:]==candidate[:,:,None]).sum(2)>1
    return np.where(duplicate,a,candidate)

def run():
    ids,g,_,_=champion()
    keys=['v569_prefix_only','v570_early_reference','v571_compatible']
    for j,key in enumerate(keys):
        if (OUT/(key+'.json')).exists():continue
        pred={};details={}
        t=time.perf_counter()
        for i,v in enumerate(VIEWS):
            a=incumbent(v)
            k=np.load(LOCAL/'witness.npz')[v+'_reference']
            def cached(name):return np.load(OUT/(name+'.npz'))[v]
            if j==0:b=early(a,cached('v568_prefix'))
            elif j==1:
                z=np.load(ROOT/f'v558_identity/held_{v}.npz')
                b=offer(a,k,support(v,ids,i),z['p'],z['logits'][:,:,1])
            else:
                b=reconcile(a,cached(keys[0]),cached(keys[1]))
                assert np.array_equal(b,reconcile(a,cached(keys[1]),cached(keys[0])))
            assert np.array_equal(a[:,5:],b[:,5:]) and np.array_equal(k[a],k[b])
            assert np.all((a==b)|~(b[:,:,None]==a[:,None,:]).any(2))
            assert (np.diff(np.sort(b,1),1)>0).all()
            details[v]=change(g,a,b,k)
            pred[v]=b
        method=['Protect v562 suffix from all v568 offers',
                'Apply conditional reference verifier to prefix offers with partial likelihood',
                'Unopposed union of reference and reader offers preserving v562 suffix'][j]
        record(key,pred,CMD,method,dict(seconds=time.perf_counter()-t,scope='cached proposals and assignment'),details)
        print(key,'vs562',[d['vs562'] for d in details.values()],flush=True)
if __name__=='__main__':
    with threadpool_limits(2):run()

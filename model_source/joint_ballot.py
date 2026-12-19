"""Join non-conflicting pairs. A quiet expert abstains, rather than vetoing.
Second test: re-solve reference-only slot allocation against the full old
conditional choice model after the jointly measured likelihood correction.
"""
import time,sys
import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from v522_benchmark import OUT,LOCAL,ROOT,VIEWS,champion,record,ranks,difference
from type_protection import transitions
from outside_pressure import clear
from slate_likelihood import fit,predictions,lookup
from warm_likelihood import assign
CMD='python joint_readout.py && python joint_ballot.py'
T=ROOT/'v553_joint'

def join(a,b,c):
    # Each accepted edge must be unopposed at both ends.
    assert not np.any(((a[:,:,None]==b[:,None,:])|(a[:,:,None]==c[:,None,:]))&
                      ~np.eye(10,dtype=bool)[None])
    share=(b!=a)&(c!=a)
    slots=share&(b!=c)
    want=np.where(b!=a,b,c)
    collision=((want[:,:,None]==want[:,None,:]).sum(2)>1)
    out=np.where(slots|collision,a,want)
    assert (out[:,:5]==a[:,:5]).all() and (np.diff(np.sort(out,1),axis=1)>0).all()
    return out,dict(agreed=int((share&~slots).sum()),disputed=int(slots.sum()),conflicting=int(collision.sum()))

def support(v,ids,j):
    file=T/f'posterior_{v}.npz'
    if file.exists():return dict(np.load(file))
    z=np.load(T/'held.npz')
    s=slice(4000*j,4000*(j+1))
    m=np.load(OUT/f'v485_joint_market_{v}.npz')
    p=z['p'][s];n=z['score'][s]
    assert np.array_equal(p,m['p'])
    w=m['w']
    np.testing.assert_allclose(z['base'][s]*w[0]-w[1]-m['price'],m['s'],atol=1e-5)
    cost,_=clear(p,n,w)
    logits=n*w[0]-w[1]-cost
    arc=predictions(v,ids,'v485_joint_market')
    u=arc['u']
    x=arc['x'].astype('d')
    r=np.arange(len(u))[:,None]
    ix=np.stack([np.searchsorted(row,target) for row,target in zip(u,p)])
    assert np.array_equal(u[r,ix],p)
    y=np.zeros_like(x)
    y[r,ix]=softmax(logits,1)
    z=fit(x,y)
    result=dict(u=u,x=x,y=y,z=z)
    np.savez(file,**result)
    return result

def run():
    ids,g,a,_=champion()
    keys=['v555_ballot','v556_allocation']
    for j,key in enumerate(keys):
        if (OUT/(key+'.json')).exists():continue
        t=time.perf_counter()
        pred={};details={}
        for n,v in enumerate(VIEWS):
            k=np.load(LOCAL/'witness.npz')[v+'_reference']
            if not j:
                b,c=[np.load(OUT/(name+'.npz'))[v] for name in ('v545_certificate','v554_slate')]
                out,info=join(a[v],b,c)
            else:
                both=np.load(OUT/'v555_ballot.npz')[v]
                # Keep all accepted changes to cold slots. Never renumber
                # the other slots or promote products across reference status.
                base=np.where(k[a[v]],a[v],both)
                assert (np.diff(np.sort(base,1),axis=1)>0).all()
                f=support(v,ids,n)
                out,info=assign(base,k,f)
                info['vs555']=difference(ranks(out,g),ranks(both,g))
            details[v]=dict(**info,transitions=transitions(g,k,a[v],out))
            pred[v]=out
        record(key,pred,CMD,['Union of compatible semantic and joint reader changes, abstention on conflicts',
                     'Redo reference slot choice by partial likelihood with joint reader and preserve cold edges'][j],
                     dict(seconds=time.perf_counter()-t,scope='cached expert decisions and cohort reallocation'),details)

def check():
    a=np.arange(10)[None].repeat(5,0);b=a.copy();c=a.copy()
    b[:,5]=11;c[0,5]=11;c[1,5]=12;c[2,6]=11;c[3,6]=12;c[4,6]=12
    r,_=join(a,b,c)
    assert (r[:,:5]==a[:,:5]).all() and (r[1:3]==a[1:3]).all()
    assert (r[0]==b[0]).all() and (r[3:,5:7]==[11,12]).all()
    assert np.array_equal(join(a,c,b)[0],r) and np.array_equal(join(a,a,b)[0],b)
    print('ballot agreement, collision, reversal and abstention OK')
if __name__=='__main__':
    with threadpool_limits(2):
        check()
        if '--check' not in sys.argv:run()

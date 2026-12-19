"""Scale the *fraction* of competing buyers, not the count, to a new cohort.
One grouped development slope, no historical label-dependent decisions.
"""
import json,time
import torch
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from inverse_inventory import Space,train,TOP,T
from reference_verifier import save
from v522_benchmark import ROOT,OUT,VIEWS,DEV,N,LOCAL,ranks,difference,record,champion
from unindexed_test import blocks
from cold_neighborhood import correction
CMD='python inverse_inventory.py && python inventory_transfer.py'

@torch.inference_mode()
def competition(space,rows,p,dest):
    # Evaluate each product against every review bundle. Retain only the
    # pressure on nominated queries. No query is its own rival.
    n=len(rows)
    assert p.shape[0]==n and n>=DEV
    width=round(TOP*n/DEV)
    x=np.full(p.shape,np.nan,'f')
    seconds=0.
    for j in range(4):
        path=T/f'{dest}_competing{j}.npz'
        mask=space.group[p]==j
        docs=np.flatnonzero(space.group==j)
        if not path.exists():
            t=time.perf_counter()
            model,z=train(j,None)
            y=np.full(p.shape,np.nan,'f')
            a,b=np.where(mask)
            pos=np.searchsorted(docs,p[a,b])
            for start in range(0,len(docs),384):
                sl=docs[start:start+384]
                chosen=np.where((pos>=start)&(pos<start+len(sl)))[0]
                if not len(chosen):continue
                # Avoid materializing a 50000 x cohort matrix.
                scores=[];credit=[]
                for l in range(0,n,4000):
                    feat=space.compute(rows[l:l+4000],sl)
                    scores.append(model((torch.from_numpy(feat)-z['mean'])/z['scale']).numpy())
                    credit.append(feat[:,:,0]+feat[:,:,1]+feat[:,:,2]+feat[:,:,3]+.5*feat[:,:,4])
                merits=np.hstack(credit)
                idx=np.argpartition(-merits,width-1,axis=1)[:,:width]
                value=np.take_along_axis(np.hstack(scores),idx,1)
                evidence=np.exp(np.clip(value.astype('d'),-45,45))/width
                i=a[chosen];k=pos[chosen]-start
                # Exclude the focal row explicitly, avoiding cancellation.
                rival=(idx[k]!=i[:,None])
                y[i,b[chosen]]=-np.log1p((evidence[k]*rival).sum(1))
            assert np.isfinite(y[mask]).all()
            save(path,x=y[mask],items=p[mask],seconds=time.perf_counter()-t)
            print(dest,'buyer block',j,'seconds',round(time.perf_counter()-t,1),flush=True)
        z=np.load(path)
        assert np.array_equal(z['items'],p[mask])
        x[mask]=z['x'];seconds+=float(z['seconds'])
    assert np.isfinite(x).all() and np.max(x)<=0
    return x,seconds

def prepare():
    dst=T/'transfer.npz'
    if dst.exists():return np.load(dst)
    assert json.loads((OUT/'v584_occupancy.json').read_bytes())['details']['transfer']
    p,k=blocks(False)
    space=Space()
    # Reconcile the same formula against every original 800-query decision.
    dev=T/'dev_replay.npz'
    if not dev.exists():
        # Direct comparison for the stored 32 alternatives of a few documents.
        prior=np.load(T/'development.npz')
        ref=prior['logits']-prior['raw']
        docs=np.arange(10)
        feat=space.compute(N+np.arange(DEV),docs)
        from inverse_inventory import nominate
        _,ix=nominate(feat)
        logits=prior['raw'][:,docs].T
        score=np.exp(np.take_along_axis(logits,ix,1).astype('d'))/TOP
        held=np.arange(DEV)[:,None,None]
        check=-np.log1p((score[None]*(ix[None]!=held)).sum(2))
        np.testing.assert_allclose(ref[:,docs],check,atol=3e-6)
        save(dev,count=check.size)
    a,b=np.split(p,2)
    x,t=competition(space,np.arange(N+DEV,len(space.q)),np.hstack([a,b]),'held')
    x=np.vstack(np.split(x,2,axis=1))
    save(dst,p=p,x=np.where(k,0.,x),seconds=t)
    return np.load(dst)

def repair(z,x,k):
    w=float(np.load(T/'v584_occupancy.npz')['weights'][-1])
    y=correction(z,x,k,w)
    assert np.array_equal(y[k],z[k])
    np.testing.assert_allclose(logsumexp(z,1),logsumexp(y,1),atol=1.e-6)
    return y

def run():
    key='v585_inventory'
    if (OUT/(key+'.json')).exists():return
    from omitted_gate import sort
    from verify_identity_gain import features
    f=prepare()
    p,k=blocks(False)
    z=np.load(ROOT/'v553_joint/held.npz')
    assert np.array_equal(f['p'],p) and np.array_equal(p,z['p'])
    base=z['score']+features(False,1,p)@np.load(ROOT/'v558_identity/v559_identity.npz')['beta']
    t=time.perf_counter()
    changed=repair(base,f['x'],k)
    r=sort(p,changed)
    sec=time.perf_counter()-t
    old=sort(p,base)
    _,g,a,_=champion()
    info={};pred={}
    for v,s,b in zip(VIEWS,np.split(r,2),np.split(old,2)):
        pred[v]=s
        info[v]=dict(vs_same_ranker=difference(ranks(s,g),ranks(b,g)),
            vs571=difference(ranks(s,g),ranks(np.load(OUT/'v571_compatible.npz')[v],g)))
    print(info,flush=True)
    record(key,pred,CMD,'Counterfactual competing-buyer density on a fixed joint shortlist',
           dict(seconds=float(f['seconds'])+sec,scope='four held buyer blocks and correction after v553 and v559'),info)
if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):run()

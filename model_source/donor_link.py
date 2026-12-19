"""Frozen transfer to LINK. Same candidate sets and split-specific references.
No calibration, training, blending, or outcome inspection here."""
import sys,time
import torch
import numpy as np
from scipy.special import logsumexp
from donor_challenge import Inputs,train,fixed,build,leaders,pace
from donor_seats import (D,V,SOURCE,DEST,design,model,prepare,decide,snapshot,
                         datafile,threadpool_limits,save,commit,sha)
from donor_joint import N,TAGS,PRIMARY,FILE,apply,cache,checkpoint,arrays,roots
from graph_link import SOURCE as ALT,dst,inputs,R
from open_proof import read

LOCK=D/'link.npz'
BASE=R/'deep_graph/link.npz'
def supplemental(v):return D/f'add_{v}.npz'
def inputs_link():
    return [sha(p) for p in [ALT,BASE,FILE,*[dst(i) for i in range(4)],*map(supplemental,V)]]
def link():
    x=np.load(ALT)
    a=np.load(SOURCE)
    assert np.array_equal(a['q'],x['q'])
    q,p,k=[x[m] for m in ['q','p','k']]
    assert np.array_equal(np.sort(2*p+k,1),np.sort(2*a['p']+a['k'],1))
    _,_,tr,b,h=design()
    assert np.array_equal(q,np.tile(tr,2))
    assert sha(BASE)==read(BASE.parent/'result.json')['link']['source']
    d=np.load(BASE)
    assert np.array_equal(d['q'],q) and d['tags'][-1]=='deep'
    order=d['orders'][-1]
    score=np.empty(p.shape,'f')
    for i in range(4):
        panel=np.load(dst(i))
        ix=b[q]==i
        assert panel['proof'].tolist()==inputs(i)
        assert np.array_equal(panel['p'],p[ix]) and np.array_equal(panel['q'],q[ix])
        score[ix]=panel['logits']
    assert np.array_equal(score[k],d['raw'][-1][k])
    assert np.array_equal(d['orders'][1],np.argsort(-score,axis=1,kind='stable'))
    return q,p,k,score,order

def extras(verify):
    q,p,k,s,_=link()
    data=None
    for v,t in zip(V,np.split(np.arange(len(q)),2)):
        at=leaders(p[t],k[t],s[t])
        eligible=q[t,None].astype('i8')*50000+np.take_along_axis(p[t],at,1)
        keys,raw,cloud=snapshot(v)
        needed=np.setdiff1d(eligible,keys)
        f=supplemental(v)
        if f.exists():
            z=np.load(f)
            assert z['prior']==sha(datafile(v)) and np.array_equal(z['keys'],needed)
            continue
        assert not verify
        if data is None:
            data=Inputs()
            train(data)
            net=fixed()
        # Reproduce known pairs in the small batch to check the exact
        # reference-specific deletion and tolerate half precision rounding.
        control=np.linspace(0,len(keys)-1,64,dtype=int)
        tick=time.perf_counter()
        a,b=build(data,net,v,np.r_[keys[control],needed],universe=keys)
        np.testing.assert_allclose(raw[control],a[:64],atol=.022,rtol=.002)
        np.testing.assert_allclose(cloud[:,control],b[:,:64],atol=.045,rtol=.002)
        save(f,keys=needed,raw=a[64:],cloud=b[:,64:],prior=sha(datafile(v)),
             seconds=time.perf_counter()-tick,peak=torch.cuda.max_memory_allocated()/2**20)
        print(v,'new pairs',len(needed),flush=True)
        pace()

def pack(v):
    keys,raw,cloud=snapshot(v)
    z=np.load(supplemental(v))
    keys=np.r_[keys,z['keys']]
    ix=keys.argsort()
    assert (np.diff(keys[ix])>0).all()
    return keys[ix],np.vstack([raw,z['raw']])[ix],np.concatenate([cloud,z['cloud']],1)[:,ix]

def admissions(q,p,k,s,n,x):
    # Keep the same nominees, proposal evidence and duplicate handling.
    # Only those catalog-admission variables that depend on the prior
    # reader's score distribution are re-evaluated for this reader.
    old=np.where(k,s,-np.inf).astype(float)
    top=old.max(1,keepdims=True)
    mass=logsumexp(old,axis=1,keepdims=True)
    other=logsumexp(np.where(k,-np.inf,s),axis=1,keepdims=True)
    x=x.copy()
    x[:,:,4]=mass-top
    x[:,:,5]=mass-other
    x[:,:,6]=top
    return q,p,k,old-top,n,x

def run(verify):
    assert np.load(FILE)['roots'].tolist()==roots()
    extras(verify)
    q,p,k,s,order=link()
    _,_,tr,b,h=design()
    start=time.perf_counter()
    pred=np.full((2,N,len(q),10),-1,'i')
    times=np.full((N,len(q)),-1,'i')
    full=np.take_along_axis(k,order,1)
    iw=full.cumsum(1)
    ic=(~full).cumsum(1)
    for v,ix in zip(V,np.split(np.arange(len(q)),2)):
        table=pack(v)
        a=np.load(cache(v))
        support=a['keys'],a['values']
        for i in range(4):
            m=dict(np.load(model(i)))
            prior=dict(np.load(checkpoint(i)))
            for u,old in arrays(i,v,support):
                if u//2!=i:continue
                idx=ix[h[q[ix]]==u]
                block=dict(q=q[idx],p=p[idx],k=k[idx],s=s[idx])
                assert np.array_equal(old[0],block['q'])
                _,_,_,diff,x,c=prepare(block,table)
                scores=decide(m,diff,x,c)
                sizes=np.concatenate([full[idx,:10].sum(1)[None],(scores>0).sum(2)])
                times[:,idx]=sizes
                data=admissions(**block,n=old[4],x=old[5])
                for j,count in enumerate(sizes):
                    selected=np.where(full[idx],iw[idx]<=count[:,None],ic[idx]<=10-count[:,None])
                    assert (selected.sum(1)==10).all()
                    choose=order[idx][selected].reshape(-1,10)
                    result=apply(data,choose,prior)
                    pred[:,j,idx]=result[[0,2]]
    assert (times>=0).all() and (pred>=0).all()
    assert np.array_equal(pred[0,0],np.take_along_axis(p,order[:,:10],1))
    new=np.concatenate([pred[:,0],pred[0,1:],pred[1,1:]])
    if LOCK.exists():
        f=np.load(LOCK)
        assert f['roots'].tolist()==inputs_link() and np.array_equal(f['pred'],new)
        assert np.array_equal(f['sizes'],times)
    else:
        assert not verify
        save(LOCK,pred=new,q=q,tags=TAGS,primary=PRIMARY,sizes=times,roots=inputs_link(),
             seconds=time.perf_counter()-start,commit=commit())
    print('locked LINK',sha(LOCK)[:12],flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--replay' in sys.argv)

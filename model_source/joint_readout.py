"""Measure incremental value only on common, directly scored nominations.
Keep the probability of each group (reference or not) and off-slate alternatives
fixed. Re-estimate the allocation inside each group jointly. No expert absence
is a negative vote. Grouped development is the sole source of fitted weights.
"""
import time,json
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from threadpoolctl import threadpool_limits
from v522_benchmark import N,DEV,OUT,LOCAL,VIEWS,ROOT,champion,record,ranks,difference
from omitted_gate import sort,DEST
from passage_increment import cached_logits
from full_shift import shifts
from conditional_frontier import snapshot
from stateful_odds import certify
from retrieval_ratio import decide
from outside_pressure import clear
from type_protection import transitions
from fusion_benchmark import prior
from choice_fusion import lookup
CMD='python joint_readout.py'
T=ROOT/'v553_joint'
T.mkdir(exist_ok=True)
E=ROOT/'v548_exposure'
U=ROOT/'v529_views'
def save(name,**values):
    file=T/(name+'.npz')
    if not file.exists():
        tmp=file.with_suffix('.tmp.npz')
        np.savez(tmp,**values)
        tmp.replace(file)

def groups(known):
    return np.stack([~known,known],1)

def norm(s,k):
    # Log partition on each type. Empty sets have no items to normalize.
    m=groups(k)
    z=logsumexp(np.where(m,s[:,None,:],-np.inf),axis=2)
    return np.where(k,z[:,1,None],z[:,0,None])

def local(p,head):
    idx=lookup(head,p,np.broadcast_to(np.arange(p.shape[1]),p.shape))
    assert np.isfinite(idx).all()
    return idx.astype(int)

def gather(x,i):return x[np.arange(len(i))[:,None],i]

def direct(dev,v,h,offset):
    """Evaluate the learned folded metric directly, even on disjoint slates."""
    from large_geometry import original
    from sklearn.preprocessing import normalize
    name=f'distance_{dev}_{v}'
    path=T/(name+'.npz')
    if path.exists():
        z=np.load(path)
        assert np.array_equal(h,z['head'])
        return z['metric']
    q,docs=original()
    out=np.full(h.shape,np.nan)
    for j in range(4):
        z=np.load(ROOT/f'v527_large/metric{j}.npz')
        ix=z['docs'];m=z['M']
        n=np.full(50000,-1)
        n[ix]=np.arange(len(ix))
        a,b=np.where(n[h]>=0)
        u=n[h[a,b]]
        y=normalize(docs[ix]-z['c'])
        x=normalize(q[offset]-z['mu'])
        xm=x@m
        d=(y*(y@m)).sum(1)
        c=(x*xm).sum(1)
        for t in range(0,len(a),1024):
            sl=slice(t,t+1024)
            i,k=a[sl],u[sl]
            out[i,b[sl]]=np.einsum('ij,ij->i',xm[i],y[k])-.5*(c[i]+d[k])
    assert np.isfinite(out).all()
    save(name,head=h,metric=out)
    return out

def channels(dev,p,head):
    known=[];raw=[];support=[];jj=[]
    offset=slice(0,DEV) if dev else slice(DEV,None)
    for v,a,h in zip(VIEWS,np.split(p,2),np.split(head,2)):
        data=np.load(U/f'channels_{v}.npz')
        assert np.array_equal(data['p'][offset],a)
        i=local(a,h)
        x=gather(data['x'][offset],i)
        k=np.load(ROOT/f'v310_exchange/dev_{v}.npz')['known'] if dev else np.load(LOCAL/'witness.npz')[v+'_reference']
        known.append(k[h]);raw.append(x);jj.append(i)
        metric=direct(dev,v,h,offset)
        avg=np.empty(50000)
        for j in range(4):
            docs=np.load(ROOT/f'v527_large/metric{j}.npz')['docs']
            avg[docs]=np.load(E/f'part{j}.npz')['avg']
        dist=metric-.5*avg[h]
        expected=np.load(E/'catalog.npz')
        check=lookup(h,expected['p'][offset],expected['s'][offset])
        obs=np.isfinite(check)
        np.testing.assert_allclose(dist[obs],check[obs],atol=3.e-5)
        support.append(25*dist)
    return np.vstack(known),np.vstack(raw),np.vstack(support),np.vstack(jj)

def design(b,logit,dist,x,avg,w):
    # Condition on the same other evidence, so coincident semantic lists
    # cannot each claim the full gain. The E5 stage uses omitted product fits.
    joint=x.astype('d')@w[:-1]+avg*w[-1]
    return np.stack([b,logit,dist,joint],2)

def estimate(features,y,k,take):
    # Same product in two reference simulations counts once in total.
    select=take&y.any(1)
    y=y[select];k=k[select];x=features[select].astype('d')
    keep=k==(k&y).any(1,keepdims=True)
    def cost(w):
        s=np.where(keep,x@w,-np.inf)
        err=softmax(s,1)-y
        diff=w-np.array([1.,0.,0.,0.])
        return (.5*(logsumexp(s,1).sum()-s[y].sum())+4*diff@diff,
                .5*np.einsum('ij,ijk->k',err,x)+8*diff)
    res=minimize(cost,[1,0,0,0],jac=True,bounds=[(.1,2.)]+[(0,2.)]*3,method='L-BFGS-B')
    assert res.success and np.isfinite(res.x).all()
    return res.x

def patch(base,x,k,weight,idx):
    local=gather(base,idx)
    tilted=x@weight
    after=tilted+norm(local,k)-norm(tilted,k)
    out=base.astype('d').copy()
    out[np.arange(len(idx))[:,None],idx]=after
    np.testing.assert_allclose(norm(after,k),norm(local,k),atol=2e-6)
    np.testing.assert_allclose(logsumexp(out,1),logsumexp(base.astype('d'),1),atol=3e-6)
    return out

def dev():
    key='v553_joint'
    if (OUT/(key+'.json')).exists():return
    t=time.perf_counter()
    b=np.load(ROOT/'v531_innovation/controls.npz')
    p=b['p'];z=b['base'].astype('d');fold=b['fold'];bases=b['bases']
    j=np.load(E/'fits.npz')
    assert np.array_equal(np.tile(j['which'][:DEV],2),fold)
    old=sort(p,z)
    assert np.array_equal(old,np.load(OUT/'v484_joint.npz')['rank'])
    f=np.load(OUT/'v458_passage.npz')
    head=f['base'][:,:25];logit=f['raw']
    k,x,dist,idx=channels(True,p,head)
    g=np.tile(np.load(LOCAL/'layout.npz')['gold'][N:N+DEV],2)
    y=head==g[:,None]
    coeff=[];prediction=z.copy();inference=0.
    for i,w in enumerate(j['beta']):
        a=(bases[i] if i<5 else b['full']).astype('d')
        evalrow=fold==i
        assert not np.intersect1d(g[evalrow],g[~evalrow]).size
        features=design(gather(a,idx),logit,dist,x,j['avg'][head],w)
        beta=estimate(features,y,k,~evalrow)
        coeff.append(beta)
        if i==5:break
        np.testing.assert_allclose(a[evalrow],z[evalrow],atol=5e-6)
        tic=time.perf_counter()
        prediction[evalrow]=patch(a[evalrow],features[evalrow],k[evalrow],beta,idx[evalrow])
        inference+=time.perf_counter()-tic
    rank=sort(p,prediction)
    target=p==g[:,None]
    gain=((prediction-z)*target).sum(1)-logsumexp(prediction,1)+logsumexp(z,1)
    def parts(r):return dict(zip(VIEWS,np.split(r,2)))
    info={}
    for n,v in enumerate(VIEWS):
        sl=slice(n*DEV,(n+1)*DEV)
        info[v]=dict(delta=difference(ranks(rank[sl],g[sl]),ranks(old[sl],g[sl])),
                     log_gain=float(gain[sl][target[sl].any(1)].mean()))
    gate=all(d['delta']['net']>0 and d['log_gain']>0 for d in info.values())
    save('dev',beta=coeff,rank=rank,score=prediction)
    detail=dict(transfer=gate,parts=info,weights=np.stack(coeff).tolist())
    record(key,parts(rank),CMD,'Conditional joint passage and two exposure-corrected E5 scores on shared type groups',
           dict(train=time.perf_counter()-t-inference,seconds=inference,scope='fit includes cached feature alignment'),detail,
           dev=('v484_joint',parts(old),fold[:DEV]))
    print(info,'weights',np.round(coeff[-1],4),'transfer',gate,flush=True)

def apply_to_slate(v,p,z,s,ids,anchor,old,delta):
    m=np.load(OUT/f'v485_joint_market_{v}.npz')
    price,_=clear(p,z,m['w'])
    post=z*m['w'][0]-m['w'][1]-price
    k=np.load(LOCAL/'witness.npz')[v+'_reference']
    proposal=decide(anchor,prior(v,ids),p,post-s,post)
    return certify(anchor,old,proposal,k,snapshot(v),p,delta,delta+(post-s),post)

def transfer():
    key='v554_slate'
    if (OUT/(key+'.json')).exists() or not json.loads((OUT/'v553_joint.json').read_bytes())['details']['transfer']:return
    t=time.perf_counter()
    ids,g,a,old=champion()
    ps=[];bases=[];heads=[];scores=[];deltas=[]
    for v in VIEWS:
        p,s,_,(_,_,delta)=shifts(v)
        b=np.load(DEST/f'pressure_{v}.npz')
        h=np.load(OUT/f'v436_bundle_market_{v}.npz')
        model=np.load(OUT/f'v485_joint_market_{v}.npz')
        base=b['score']+h['delta']
        heads.append(sort(p,base)[:,:25])
        ps.append(p);bases.append(base+model['delta']);scores.append(s);deltas.append(delta)
    head=np.vstack(heads);z=np.vstack(bases).astype('d')
    k,x,dist,idx=channels(False,np.vstack(ps),head)
    j=np.load(E/'fits.npz')
    raw=cached_logits(head)
    features=design(gather(z,idx),raw,dist,x,j['avg'][head],j['beta'][-1])
    coef=np.load(T/'dev.npz')['beta'][-1]
    new=patch(z,features,k,coef,idx)
    save('held',p=np.vstack(ps),idx=idx,score=new,base=z)
    pred={};detail={}
    for v,p,b,s,delta in zip(VIEWS,ps,np.split(new,2),scores,deltas):
        pred[v]=apply_to_slate(v,p,b,s,ids,a[v],old[v],delta)
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        detail[v]=transitions(g,known,a[v],pred[v])
    record(key,pred,CMD,'Joint conditional readout applied on common support with fixed incumbent certificates',
           dict(seconds=time.perf_counter()-t,scope='cached inputs, posterior, market and certificate'),detail)
if __name__=='__main__':
    with threadpool_limits(2):
        dev()
        transfer()

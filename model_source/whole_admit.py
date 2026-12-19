"""Nested, conditional choice over old and newly retrieved reference items.
Keep nonreference choices fixed. No development list, target or hit
indicator is passed into apply()."""
import time,sys
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize,minimize_scalar
from whole_support import cache,inputs,panels,design,sha,save,D,V,commit,ADMIT,threadpool_limits
from whole_nested import path
from whole_choice import LOCK,ANCHOR,SOURCE

TARGET=D/'admission.npz'
TAGS=['deep','density','catalog','residual']
def proof():
    return [sha(p) for p in (SOURCE,ANCHOR,LOCK,*[cache(v) for v in V])]

def arrays(i,v,support):
    g,f,tr,b,h=design()
    index,values=support
    for u in range(8):
        data=np.load(path(i,u,v))
        q,p,k,s,n=[data[t] for t in ['q','p','k','s','new']]
        assert np.array_equal(q,tr[h[tr]==u])
        assert not (np.diff(np.sort(np.c_[p,n],axis=1),axis=1)==0).any()
        pos=q.astype('i8')[:,None]*50000+n
        row=np.searchsorted(index,pos)
        assert np.array_equal(index[row],pos)
        x=values[row]
        # Decompose the numerator over existing products, leaving its
        # entropy and its competition from the other role as observables.
        old=np.where(k,s,-np.inf).astype(float)
        top=old.max(1,keepdims=True)
        mass=logsumexp(old,axis=1,keepdims=True)
        other=logsumexp(np.where(k,-np.inf,s),axis=1,keepdims=True)
        joint=data['joint']
        expand=lambda z:np.broadcast_to(z,joint.shape)
        a=np.stack([joint,joint-data['memory'][:,None],joint-data['best'][:,None],
                    np.log(data['rank']),expand(mass-top),expand(mass-other),
                    expand(top),expand(np.log(k.sum(1,keepdims=True)))],2)
        # Only the final channel family measures the direction left after
        # the known description is removed from both sets of reviews.
        y=np.concatenate([a,x[:,:,:15],x[:,:,23:],x[:,:,15:23]],axis=2)
        assert np.isfinite(y).all() and y.shape[2]==34
        yield u,(q,p,k,old-top,n,y.astype('f'))

def combine(chunks):
    return [np.concatenate(z) for z in zip(*chunks)]

def fit(i,block):
    g,_,tr,b,h=design()
    q,p,k,s,n,x=block
    assert not np.intersect1d(g[q],g[tr[b[tr]==i]]).size
    old=(p==g[q,None])&k
    new=n==g[q,None]
    keep=old.any(1)|new.any(1)
    assert np.unique(g[q[keep]]).size==keep.sum()
    assert not (old.any(1)&new.any(1)).any()
    # T is estimated on the within-incumbent choice. The second stage
    # compares each new item's probability with the entire old set, whose
    # conditional probability distribution is then recovered via T.
    sel=old.any(1)
    def nll(t):return (logsumexp(t*s[sel],axis=1)-t*s[old]).mean()
    opt=minimize_scalar(nll,bounds=(.1,5.),method='bounded')
    assert opt.success
    center=x[keep].mean((0,1),dtype=float)
    scale=x[keep].std((0,1),dtype=float).clip(.001)
    X=((x[keep]-center)/scale).clip(-5,5)
    truth=new[keep].astype(float)
    coef=[]
    for d in (8,26,34):
        Z=np.ascontiguousarray(X[:,:,:d].reshape(-1,d))
        def obj(w):
            y=(Z@w[1:]+w[0]).reshape(truth.shape)
            z=np.logaddexp(0.,logsumexp(y,axis=1))
            dw=(np.exp(y-z[:,None])-truth).ravel()
            return (z.sum()-(truth*y).sum()+4*w[1:]@w[1:],
                    np.r_[dw.sum(),dw@Z+8*w[1:]])
        init=np.zeros(1+d)
        init[0]=np.log(truth.sum()/(ADMIT*sel.sum()))
        fit=minimize(obj,init,jac=True,method='L-BFGS-B',options=dict(maxiter=180))
        assert fit.success and np.isfinite(fit.x).all()
        coef.append(np.pad(fit.x,(0,34-d)))
    return dict(temp=opt.x,center=center,scale=scale,coef=coef,
                shape=[int(sel.sum()),int(truth.sum())])

def apply(block,anchor,model):
    q,p,k,s,n,x=block
    top=anchor[:,:10]
    role=np.take_along_axis(k,top,1)
    prev=np.take_along_axis(p,top,1)
    rows,cols=np.where(role)
    loc=role.cumsum(1)[rows,cols]-1
    weight=model['temp']*s
    inside=weight-logsumexp(weight,axis=1,keepdims=True)
    take=lambda a:np.take_along_axis(a,np.argsort(-inside,1,kind='stable')[:,:10],1)
    assert np.array_equal(take(p)[rows,loc],prev[rows,cols])
    orig=take(inside)
    z=((x-model['center'])/model['scale']).clip(-5,5)
    result=[prev]
    for w in model['coef']:
        logit=z@w[1:]+w[0]
        sources=np.c_[take(p),n]
        ranking=np.argsort(-np.c_[orig,logit],1,kind='stable')[:,:10]
        out=prev.copy()
        out[rows,cols]=sources[rows,ranking[rows,loc]]
        assert (np.diff(np.sort(out,axis=1),axis=1)>0).all()
        assert np.array_equal(out[~role],prev[~role])
        result.append(out)
    return np.stack(result)

def checkpoint(i):return D/f'admit_{i}.npz'
def run(replay=False):
    g,_,tr,b,h=design()
    orig=np.load(SOURCE)
    q,p,k=[orig[w] for w in ['q','p','k']]
    anchor=np.load(ANCHOR)
    order=anchor['orders'][-1]
    assert np.array_equal(q,anchor['q']) and np.array_equal(q,np.tile(tr,2))
    out=np.full((len(TAGS),len(q),10),-1,'i')
    proposed=np.full((len(q),ADMIT),-1,'i')
    cache_data={}
    sig=proof()
    for v in V:
        a=np.load(cache(v))
        assert a['inputs'].tolist()==inputs(v)
        cache_data[v]=(a['keys'],a['values'])
    for i in range(4):
        t=time.perf_counter()
        hold=[];train=[]
        for vi,v in enumerate(V):
            for u,block in arrays(i,v,cache_data[v]):
                if u//2==i:
                    ix=np.searchsorted(tr,block[0])+vi*len(tr)
                    assert np.array_equal(p[ix],block[1]) and np.array_equal(k[ix],block[2])
                    hold.append((ix,block))
                else:train.append(block)
        dst=checkpoint(i)
        if dst.exists():
            model=dict(np.load(dst))
            assert model['inputs'].tolist()==sig
        else:
            assert not replay
            model=fit(i,combine(train))
            save(dst,**model,inputs=sig,seconds=time.perf_counter()-t,commit=commit())
        for ix,block in hold:
            assert (out[:,ix]==-1).all()
            pred=apply(block,order[ix],model)
            row=tuple(x[:1] for x in block)
            assert np.array_equal(pred[:,:1],apply(row,order[ix[:1]],model))
            out[:,ix]=pred
            proposed[ix]=block[4]
        print('fold',i,'warm fit inside/fresh',model['shape'],'T inv',round(float(model['temp']),3),flush=True)
    assert (out>=0).all() and (proposed>=0).all()
    assert np.array_equal(out[0],np.load(LOCK)['pred'][0])
    sources=sig+[sha(checkpoint(i)) for i in range(4)]
    if TARGET.exists():
        a=np.load(TARGET)
        assert a['sources'].tolist()==sources and a['tags'].tolist()==TAGS
        assert np.array_equal(out,a['pred']) and np.array_equal(proposed,a['proposed'])
    else:
        assert not replay
        save(TARGET,q=q,pred=out,proposed=proposed,tags=TAGS,sources=sources,commit=commit())
    print('locked',sha(TARGET)[:12],flush=True)

if __name__=='__main__':
    with threadpool_limits(2):run('--replay' in sys.argv)

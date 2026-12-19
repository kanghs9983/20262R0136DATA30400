"""Infer correlated buyers without access to gold IDs, cohort arm, or target labels.
Null pairs are cross-market (development vs omitted), while positive pairs are
different reviews of each same development product. No classification on test.
"""
from scipy.special import logsumexp
from scipy.sparse import csr_matrix
from scipy.optimize import minimize_scalar
import numpy as np
from cohort_test import OUT,DEV,run,threadpool_limits,cavity

def belief(p,s):
    # Keep the dummy option in the denominator.
    w=np.exp(s-np.logaddexp(0.,logsumexp(s,axis=1))[:,None]).astype('f')
    return csr_matrix((w.ravel(),p.ravel(),np.arange(0,w.size+1,p.shape[1])),
                      shape=(len(p),50000))

def norm(x):return x/np.maximum(1e-6,np.linalg.norm(x,axis=1,keepdims=True))

def signature(q,p,s):
    post=belief(p,s)
    thin=post.copy()
    thin.data[thin.data<.001]=0
    thin.eliminate_zeros()
    return norm(q),thin

def sim(a,b):
    # Complement semantic agreement with confidence in the same catalog item.
    return a[0]@b[0].T+.25*np.sqrt((a[1]@b[1].T).toarray())

def evidence(q,p,s,ref,pair):
    n=len(s)
    a=signature(q,p,s)
    # Poisson mixture on unordered pairs. Do not use the true repetition rate.
    bins=np.r_[-np.inf,np.arange(.30,.91,.05),np.inf]
    counts=np.zeros(len(bins)-1)
    null=np.full_like(counts,.5)
    index=np.empty(n,int)
    best=np.empty(n,'f')
    for l in range(0,n,128):
        ix=np.arange(l,min(l+128,n))
        part=a[0][ix],a[1][ix]
        obs=sim(part,a)
        obs[np.arange(len(ix)),ix]=-np.inf
        index[ix]=obs.argmax(1)
        best[ix]=obs.max(1)
        counts+=np.histogram(obs[ix[:,None]<np.arange(n)],bins)[0]
        null+=np.histogram(sim(part,ref),bins)[0]
    assert counts.sum()==n*(n-1)//2
    null/=null.sum()
    pos=np.histogram(pair,bins)[0].astype('d')+.5
    pos/=pos.sum()
    t=n*(n-1)/2
    def nll(f):
        expected=(t-f*n/2)*null+f*n/2*pos
        return float(expected.sum()-counts@np.log(expected))
    fit=minimize_scalar(nll,bounds=(0.,1.),method='bounded')
    # A conservative global abstention rule, not a calibrated significance test.
    gain=nll(0.)-fit.fun
    f=fit.x if gain>8 else 0.
    rate=f*n/2
    post=rate*pos/((t-rate)*null+rate*pos)
    soft=post[np.searchsorted(bins[1:],best,side='right')]
    soft*=index[index]==np.arange(n)
    return index,soft,float(f),dict(repeat_hat=float(f),ll_gain=gain,
                                    paired_mass=float(soft.sum()),pairs=int((soft>.5).sum()//2))

def adapt(q,p,s,ref,pair,pressure=None,pair_only=False):
    if pressure is None:pressure=cavity(p,s,[1.,0.])[0]
    j,w,f,stats=evidence(q,p,s,ref,pair)
    return share(p,s,j,w,f,pressure,pair_only),stats

def share(p,s,j,w,f,pressure,pair_only):
    # Temper exclusion when repeats are plausible. Mix the original posterior
    # with the conditional joint posterior of the two buyers on the same slate.
    soften=pressure.copy() if pair_only else (1-f)*pressure
    hit=np.flatnonzero(w>0)
    if len(hit):
        post=belief(p,s)
        matched=np.empty(p[hit].shape,'f')
        for l in range(0,len(hit),48):
            idx=hit[l:l+48]
            matched[l:l+48]=np.take_along_axis(post[j[idx]].toarray(),p[idx],1)
        # In the pair-only arm, the shared hypothesis removes the single-owner
        # cost on that link alone. Unrelated queries retain all competition.
        base=s[hit]-soften[hit]
        mass=np.exp(base-logsumexp(base,1)[:,None])
        if pair_only:
            matched*=np.exp(soften[hit].clip(0,30))
        z=(matched*mass).sum(1,keepdims=True)
        agree=matched/np.maximum(z,1.e-12)
        soften[hit]-=np.where(z>1.e-12,np.log1p(w[hit,None]*(agree-1)),0.)
    return soften

def calibration(k,full):
    z=np.load(OUT/f'market{k}.npz')
    h=np.load(OUT/f'choice{k}.npz')
    vec=z['vec'][:DEV]
    def batch(j):
        return vec[:,j],z[f'p{j}'][:DEV],h[f's{j}'][:DEV]
    a,b=[batch(j) for j in (1,2)]
    pos=sim(signature(*a),signature(*b)).diagonal().copy()
    # Use observed prompt lengths only, never choose a prior from the arm.
    ref=signature(*batch(0)) if full else signature(
        *[np.vstack([left,right]) for left,right in zip(a,b)])
    return ref,pos

def infer(p,s,v,k,full=False,pair_only=False):
    return adapt(v,p,s,*calibration(k,full),pair_only=pair_only)

if __name__=='__main__':
    with threadpool_limits(3):
        for arm,rate in [('full','full'),('single',0),('mixed',.2),('double',1)]:
            run('v321_'+arm,rate,'Marginalize repeat buyers with unsupervised market prior',
                price=lambda p,s,v,k:infer(p,s,v,k,full=arm=='full'),command='python repeat_buyers.py')

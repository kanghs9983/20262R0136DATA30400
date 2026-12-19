"""Frozen passage increments on the approved v484 panel, without retraining.
Only the v435 nominees have measurements. Preserve the combined prior mass
of those nominees and leave the remainder alone. Test OOF before transfer.
"""
import time,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from omitted_gate import OUT,LOCAL,DEST,G,N,DEV,VIEWS,control,ranks,sort,difference,record,champion
from choice_fusion import lookup
from outside_pressure import clear
from v401_benchmark import paired
from conditional_frontier import snapshot,intervene
from fusion_benchmark import prior
from type_protection import policy,transitions
from wide_consensus import compare
from full_shift import shifts
DESTINATION=OUT.parent/'v458_passages'
CMD='python passage_evaluation.py && python passage_increment.py'

def combine(p,base,subset,change):
    # Convert measured log ratio to a mass-preserving intervention in this base.
    before=lookup(subset,p,base)
    assert np.isfinite(before).all()
    score=change+before
    after=score+logsumexp(before,axis=1,keepdims=True)-logsumexp(score,axis=1,keepdims=True)
    raw=base+lookup(p,subset,after-before,fill=0)
    np.testing.assert_allclose(logsumexp(raw,1),logsumexp(base.astype('d'),1),atol=1.e-5)
    return raw

def check():
    """Synthetic scores prove invariance to row offsets and untouched tails."""
    p=np.array([[3,2,1,4,5],[1,4,5,2,3]])
    r=p[:,[3,1,2]]
    b=np.array([[1.,2.,-1.,-.2,1.2],[2.,-3.,.1,1.,0.]])
    d=np.array([[1.,2.,3.],[2.,1.,-1.]])
    a=combine(p,b,r,d)
    assert np.array_equal(a[:,[0,4]],b[:,[0,4]])
    np.testing.assert_allclose(a,combine(p,b,r,d+20),atol=1e-10)
    np.testing.assert_allclose(b,combine(p,b,r,0*d),atol=1e-10)

def dev():
    f=np.load(OUT/'v458_passage.npz')
    b=np.load(OUT/'v484_joint.npz')
    c=np.load(OUT/'v435_bundle.npz')
    assert np.array_equal(c['rank'],f['base'])
    p=control()['p']
    head=c['rank'][:,:25]
    patch=f['score']-lookup(head,p,c['score'])
    x=combine(p,b['score'],head,patch)
    old=b['rank']
    assert np.array_equal(old,sort(p,b['score']))
    new=sort(p,x)
    g=G[N:N+DEV]
    info={};ds=[]
    for j,v in enumerate(VIEWS):
        sl=slice(DEV*j,DEV*(j+1))
        hits=(p[sl]==g[:,None])
        def likelihood(s):return np.where(hits.any(1),(s[sl]*hits).sum(1)-logsumexp(s[sl],1),np.nan)
        l,r=[ranks(a[sl],g) for a in [old,new]]
        gain=float(np.nanmean(likelihood(x)-likelihood(b['score'])))
        info[v]=dict(versus484=difference(r,l),r10=float((r<=10).mean()),log_gain=gain)
        ds.append((r<=10).astype(int)-(l<=10))
    ok=all(a['versus484']['net']>0 and a['log_gain']>0 for a in info.values())
    rep=dict(stats=info,transfer=ok,paired_sum_ci=paired(sum(ds)))
    (DESTINATION/'beyond484.json').write_text(json.dumps(rep,indent=2))
    print('Fixed OOF increment',info,'advance',ok,flush=True)
    return ok

def cached_logits(p):
    q=np.tile(np.arange(N+DEV,len(G)),2)
    ids,ix=np.unique(q[:,None]*np.int64(50000)+p[:,:25],return_inverse=True)
    values=[]
    for i in range(0,len(ids),4096):
        f=np.load(DESTINATION/f'historical_v435/{i}.npz')
        assert np.array_equal(f['ids'],ids[i:i+4096])
        values.append(f['x'])
    return np.concatenate(values)[ix].reshape(len(q),25)
def run():
    check()
    r=json.loads((OUT/'v458_passage.json').read_bytes())
    if not r['transfer'] or not dev():return
    if not (OUT/'v459_passage_matched.json').exists():
        print('Matched historical scores pending',flush=True)
        return
    t=time.perf_counter()
    ids,g,a,_=champion()
    src={};raw={}
    for v in VIEWS:
        m=np.load(DEST/f'pressure_{v}.npz')
        p=m['p']
        original=m['score']+np.load(OUT/f'v436_bundle_market_{v}.npz')['delta']
        src[v]=sort(p,original)
        raw[v]=original
    logits=cached_logits(np.vstack([src[v] for v in VIEWS]))
    market={};out={};stats={};checks={}
    a0,b0=r['weights']
    for v,h in zip(VIEWS,np.split(logits,2)):
        p,prev,folds,(_,baseline,delta)=shifts(v)
        top=src[v][:,:25]
        step=(a0-1)*lookup(top,p,raw[v])+b0*h
        b=np.load(DEST/f'pressure_{v}.npz')['score']+baseline
        x=combine(p,b,top,step)
        w=np.load(OUT/f'v485_joint_market_{v}.npz')['w']
        prices,_=clear(p,x,w)
        final=x*w[0]-w[1]-prices
        market[v]=sort(p,final)
        stats[v]=dict(vs485=difference(ranks(market[v],g),ranks(sort(p,prev),g)))
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        trace=snapshot(v)
        data=lookup(trace['p'],p,delta+(final-prev))
        cold,_=intervene(trace,data,lookup(trace['p'],p,final))
        wide,_=compare(a[v],prior(v,ids),p,prev,folds,k)
        out[v]=policy(a[v],cold,wide,k)
        ref=np.load(OUT/'v522_odds.npz')[v]
        checks[v]=dict(vs522=difference(ranks(out[v],g),ranks(ref,g)),types=transitions(g,k,a[v],out[v]))
    timing=dict(seconds=time.perf_counter()-t,scope='cached BERT lift on the v485 competition')
    record('v525_reader_market',market,CMD,'Frozen measured passage update at fixed mass on v485',timing,stats)
    record('v526_reader_odds',out,CMD,'Full odds shift including measured passage correction',timing,checks)

if __name__=='__main__':
    import sys
    with threadpool_limits(2):
        if '--check' in sys.argv:check()
        else:run()

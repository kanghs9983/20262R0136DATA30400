"""v286. Compare candidate and incumbent on the same evidence sources before swapping."""
import time
import numpy as np
from fusion_benchmark import baseline,prior,VIEWS,FRAG,VEC,LOCAL,log

def gather(query,pool,score):
    out=np.empty(query.shape)
    for i in range(0,len(query),128):
        s=slice(i,i+128)
        same=query[s,:,None]==pool[s,None,:]
        out[s]=np.where(same.any(2),np.take_along_axis(score[s],same.argmax(2),1),np.nan)
    return out

def market(base,known,heads,cat,logit,bank,ref,reference):
    # A peer must place the challenger in its top ten. Each candidate is
    # compared only to tail members in its own reference stratum.
    pool,left,right=heads
    offers=bank[:,:10] if reference else cat[:,:10]
    idx=np.column_stack([base[:,5:],offers])
    x,y=[gather(idx,pool,a) for a in (left,right)]
    z=gather(idx,cat,logit)
    valid=(x>0)&(y>0)&np.isfinite(z)&(known[idx]==reference)
    valid[:,5:]&=~(offers[:,:,None]==base[:,None,:]).any(2)
    if reference:
        valid[:,5:]&=(offers[:,:,None]==cat[:,None,:10]).any(2)
    active=valid[:,:5,None]&valid[:,None,5:]
    def diff(a):return a[:,None,5:]-a[:,:5,None]
    # Both historical judges price the exchange, with a unanimous new-channel veto.
    ratio=diff(np.log(np.maximum(x,1e-12)))+diff(np.log(np.maximum(y,1e-12)))
    utility=diff(z)
    allow=active&(utility>0)&(ratio>=0)
    if reference:
        r=gather(idx,bank,ref)
        # Do not pretend absence from a 64-result truncation means a zero score.
        alternative=diff(np.where(np.isnan(r),ref[:,-1:],r))
        allow&=alternative>0
        utility=np.minimum(utility,alternative)
    else:
        allow&=(diff(x)>0)&(diff(y)>0)
    win=np.where(allow,utility,-np.inf).reshape(len(idx),-1).argmax(1)
    a=np.flatnonzero(allow.any((1,2)))
    out=base.copy()
    out[a,5+win[a]//10]=offers[a,win[a]%10]
    assert (np.diff(np.sort(out,1),axis=1)>0).all()
    return out

def run():
    base=baseline()
    cat=np.load(FRAG/'dual.npz')
    mem=np.load(VEC/'grounded.npz')
    for reference,tag in [(True,'v286_reference'),(False,'v286_cold')]:
        start=time.perf_counter();res={}
        for v in VIEWS:
            res[v]=market(base[v],np.load(LOCAL/'witness.npz')[v+'_reference'],prior(v,base['qids']),
                        cat[v],cat[v+'_score'],mem[v],mem[v+'_score'],reference)
        log(tag,res,'python paired_market.py','paired source dominance, frozen slates',dict(seconds=time.perf_counter()-start))

if __name__=='__main__':run()

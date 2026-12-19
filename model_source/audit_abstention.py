"""Locked direction-of-exchange tests for reference availability. No calibration on held labels."""
import time
import numpy as np
from fusion_benchmark import DIR,LOCAL,FRAG,VEC,VIEWS,baseline,prior,ranks,log
from paired_market import gather

CMD='python memory_edges.py && python memory_abstain.py && python audit_abstention.py'
def route(cur,known,heads,catalog,cat_score,bank,neural,v,admit_only=False):
    # If the new expert abstains from naming a reference, a reference slot
    # may go to a catalog offer only when both older judges prefer it.
    nn=neural[v];logit=neural[v+'_score']
    direct=bank[v]
    tail=cur[:,5:]
    inside=known[tail]
    m=tail[:,:,None]==catalog[:,None,:]
    cr=np.where(m.any(2),m.argmax(2),catalog.shape[1])
    def tier(pool,x):
        t=x[:,:,None]==pool[:,None,:]
        return np.where(t.any(2),t.argmax(2),pool.shape[1])
    nr=tier(nn,tail)
    br=tier(direct,tail)
    # Use the reference expert's NONE logit as a natural decision boundary.
    # Demand a direct bank witness and avoid an incumbent in either bank top ten.
    available=(logit[:,0]>0)&(tier(direct,nn[:,:1])[:,0]<10)
    target=(inside&(nr>=10)&(br>=10)&(cr>=10))
    drop=np.where(target,(nr+1)*(br+1)*(cr+1),-1).argmax(1)
    promote=available&target.any(1)&~(cur==nn[:,:1]).any(1)
    y=cur.copy()
    y[promote,5+drop[promote]]=nn[promote,0]
    if admit_only:return y,None
    # Counter-direction. The classifier needs to prefer NONE over all 96 candidates
    # collectively. Accept only a catalog top-ten offer with measured head evidence.
    a,l,r=heads
    choices=catalog[:,:10]
    valid=~known[choices]&~(choices[:,:,None]==cur[:,None,:]).any(2)
    cand=np.column_stack([tail,choices])
    h1,h2=[gather(cand,a,p) for p in (l,r)]
    def advantage(p):
        return np.log(np.maximum(p[:,None,5:],1e-15))-np.log(np.maximum(p[:,:5,None],1e-15))
    weak=target&(cr<catalog.shape[1])
    gain=np.minimum(advantage(h1),advantage(h2))
    allowed=weak[:,:,None]&valid[:,None,:]&(gain>0)&(neural[v+'_none'][:,None,None]>.5)
    use=allowed.any((1,2))
    assert not (promote&use).any()
    idx=np.where(allowed,gain,-np.inf).reshape(len(cur),-1).argmax(1)
    reverse=cur.copy()
    reverse[use,5+idx[use]//10]=choices[use,idx[use]%10]
    return y,reverse

def run():
    a=baseline()
    g=a['gold']
    cat=np.load(FRAG/'dual.npz')
    bank=np.load(VEC/'grounded.npz')
    z=np.load(DIR/'neural_bank.npz')
    info={};positive={};negative={}
    start=time.perf_counter()
    for v in VIEWS:
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        p=np.load(VEC/f'bank_{v}_eval.npz')
        assert np.array_equal(np.arange(15999,19999),p['query'])
        eligible=((p['pool']==g[:,None])&p['valid']).any(1)
        top=ranks(z[v],g)<=10
        old=ranks(bank[v],g)<=10
        pnull=z[v+'_none']
        assert np.isfinite(pnull).all() and known[z[v]].all()
        info[v]=dict(eligible=int(eligible.sum()),hits=int(top.sum()),new=int((top&~old).sum()),
            lost=int((old&~top).sum()),miss_recovery=int((top&(ranks(a[v],g)>10)).sum()),
            brier=float(np.mean((pnull-(~eligible).astype('f'))**2)),
            null_accuracy=float(np.mean((pnull>.5)==~eligible)),none_on_cold=float((pnull[~known[g]]>.5).mean()))
        positive[v],negative[v]=route(a[v],known,prior(v,a['qids']),cat[v],cat[v+'_score'],bank,z,v)
    seconds=time.perf_counter()-start
    print('reference',info)
    log('v287_edges',z,CMD,'reference only, counterfactual no-match class',
        {k:float(z[k]) for k in ['train','seconds','peak']},info)
    log('v287_admit',positive,CMD,'bank-supported positive odds against NONE',dict(seconds=seconds))
    log('v288_abstain',negative,CMD,'NONE over half, two cross judges support a cold offer',dict(seconds=seconds))

if __name__=='__main__':run()

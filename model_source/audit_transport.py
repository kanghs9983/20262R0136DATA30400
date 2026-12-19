"""v307. Evaluate transfer risk at two training depths, not agreement between rank scores."""
import time
import numpy as np
from fusion_benchmark import DIR,LOCAL,VIEWS,baseline,log,ranks
from expanded_witness import frozen,compare
from local_postings import N,DEV

def stable(a,b,c):
    change=(np.sort(b,1)!=np.sort(a,1)).any(1)
    agree=(np.sort(b,1)==np.sort(c,1)).all(1)
    use=agree&change
    return np.where(use[:,None],b,a),use

def trial():
    # Product-disjoint development proxy. Evaluate the same selection rule on
    # catalog-only top tens, never substitute this for an end-to-end validation.
    y=np.load(LOCAL/'layout.npz')['gold'][N:N+DEV]
    a=np.load(DIR/'late.npz')['rank'][:DEV,:10]
    z=np.load(DIR/'depth/samples.npz')
    import lightgbm as lgb
    from fit_depth import fields
    features=fields(z,True)[N:N+DEV]
    tree=lgb.Booster(model_file=str(DIR/'late.txt'))
    score=tree.predict(features.reshape(-1,features.shape[2]),raw_score=True,num_threads=4).reshape(features.shape[:2])
    logits=np.column_stack([np.load(DIR/'late.npz')['score'][:DEV],score])
    expanded=np.load(DIR/'depth/late.npz')
    p=expanded['pool'][:DEV]
    assert np.array_equal(p[:,64:],z['pool'][N:N+DEV])
    b,c=[np.take_along_axis(p,np.argsort(-s,axis=1,kind='stable')[:,:10],1) for s in [logits,expanded['score'][:DEV]]]
    d,use=stable(a,b,c)
    def effect(pred):
        f,g=[ranks(x,y)<=10 for x in [a,pred]]
        return dict(changed=int((np.sort(a,1)!=np.sort(pred,1)).any(1).sum()),new=int((~f&g).sum()),lost=int((f&~g).sum()))
    return dict(extended=effect(b),retrained=effect(c),consistent=effect(d))

def run():
    test=trial()
    print('catalog proxy, 800 only',test,flush=True)
    a=baseline()
    m=frozen(a)
    b=np.load(DIR/'support/v303.npz')
    c=np.load(DIR/'depth/v305.npz')
    t=time.perf_counter()
    pred={};counts={}
    for v in VIEWS:
        pred[v],admit=stable(m[v],b[v],c[v])
        assert np.array_equal(pred[v][:,:5],a[v][:,:5])
        counts[v]=int(admit.sum())
    elapsed=time.perf_counter()-t
    info=compare(a,m,pred)
    info.update(proxy=test,changed=counts)
    print('accepted',counts,flush=True)
    np.savez(DIR/'depth/v307.npz',**pred)
    log('v307_transport',pred,'python audit_transport.py',
        'v300 changes only if the entire alternative set survives training-depth perturbation',
        dict(seconds=elapsed,scope='membership comparison only'),info)

if __name__=='__main__':run()

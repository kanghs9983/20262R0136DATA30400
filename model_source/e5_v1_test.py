"""V1 only. Exact semantic retrieval on the full catalog and grouped integration.
No evaluation products are used as labels during embedding or training.
"""
import json,time
import numpy as np
from threadpoolctl import threadpool_limits
from pinned_e5_large import OUT as C,REV,NAME
from omitted_gate import N,DEV,ROOT,OUT,LOCAL,VIEWS,champion,ranks,record,evaluate
from reverse_audit import transfer
from choice_fusion import lookup
from conditional_frontier import snapshot,intervene
from fusion_benchmark import prior
from wide_consensus import compare
from type_protection import policy
CMD='python pinned_e5_large.py && python e5_v1_index.py && python e5_v1_test.py'
def read(field,n):
    x=np.empty((n,1024),'f');covered=np.zeros(n,bool)
    seconds=0.;peak=0.
    for a in range(0,n,1024):
        z=np.load(C/field/f'{a}.npz')
        assert z['revision'].item()==REV and NAME=='intfloat/e5-large'
        i=z['ix']
        assert len(i)==len(np.unique(i)) and not covered[i].any()
        covered[i]=True;x[i]=z['x']
        seconds+=float(z['seconds']);peak=max(peak,float(z['peak']))
    assert covered.all()
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    np.testing.assert_allclose(norm,1.,atol=.001)
    return x/norm,seconds,peak
def retrieval():
    path=C/'catalog.npz'
    if path.exists():return dict(np.load(path))
    d,s,p=read('passage',50000)
    q,t,h=read('query',DEV+4000)
    start=time.perf_counter()
    blocks=[];values=[]
    for j in range(0,len(q),96):
        x=q[j:j+96]@d.T
        i=np.argpartition(-x,299,axis=1)[:,:300]
        order=np.take_along_axis(x,i,1).argsort(axis=1,kind='stable')[:,::-1]
        b=np.take_along_axis(i,order,1).astype('i')
        blocks.append(b)
        values.append(np.take_along_axis(x,b,1))
    np.savez(path,p=np.vstack(blocks),s=np.vstack(values),seconds=s+t+time.perf_counter()-start,
             peak=max(h,p),q=q,d=d)
    return dict(np.load(path))

class Evidence:
    def __init__(self,z):self.q=z['q'];self.d=z['d']
    def __call__(self,p,q,k,v,dev):
        dst=C/f'votes_{v}_{dev}.npz'
        if not dst.exists():
            s=np.vstack([np.einsum('ij,ikj->ik',self.q[q[j:j+32]-N],self.d[p[j:j+32]])
                        for j in range(0,len(q),32)])
            # Remove one query constant shared by every item on the slate.
            x=(s-s.mean(1,keepdims=True))*50
            np.savez(dst,p=p,x=x,q=q)
        z=np.load(dst)
        assert np.array_equal(z['p'],p) and np.array_equal(z['q'],q)
        return z['x'][:,:,None]

def integrate():
    # Separate measurement of E5. Transfer only if it adds information over
    # the development control. Historical decisions and priors remain frozen.
    key='v472_large_incumbent'
    if (OUT/(key+'.json')).exists():return
    ids,_,base,_=champion()
    t=time.perf_counter()
    pred={};stats={}
    for v in VIEWS:
        f=snapshot(v)
        m=np.load(OUT/f'v471_large_market_{v}.npz')
        e=np.load(OUT/f'v473_wide_jackknife_{v}.npz')
        raw=np.load(C/f'votes_{v}_False.npz')
        p=m['p']
        assert np.array_equal(p,e['p']) and np.array_equal(p,raw['p'])
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        fit=np.load(OUT/'v470_large.npz')
        coefs=fit['folds']
        piece=raw['x'][None]*np.where(known[p][None],coefs[:,1,None,None],coefs[:,0,None,None])
        # E5 replaces the v453 semantic likelihood head for both incoming
        # and outgoing candidates. Never insert an unmeasured preference.
        from demand_evidence import Contrast
        from omitted_gate import extract
        h=extract(Contrast(),False,v)
        old=np.load(OUT/'v453_likelihood.npz')
        innovation=e['folds']-np.einsum('ijk,bk->bij',h,old['folds'])+piece
        cold,s=intervene(f,lookup(f['p'],p,m['delta']),lookup(f['p'],p,m['s']))
        wide,b=compare(base[v],prior(v,ids),p,m['s'],innovation,known)
        pred[v]=policy(base[v],cold,wide,known)
        stats[v]=dict(cold=s,wide=b)
    record(key,pred,CMD,'Original E5 large in the two incumbent-specific tests',
           dict(seconds=time.perf_counter()-t,scope='integration with precomputed E5 similarities'),stats)
def run():
    src=retrieval()
    _,g,base,_=champion()
    items=src['p'][DEV:]
    r=ranks(items,g)
    details=dict(checkpoint=NAME,revision=REV)
    for v in VIEWS:
        a=ranks(np.load(OUT/'v454_likelihood_market.npz')[v],g)
        b=ranks(base[v],g)
        details[v]=dict(extra_top10=int(((r<=10)&(a>10)&(b>10)).sum()),
            outside300=int(((r<=300)&(a>300)&(b>10)).sum()),
            oracle_uncompressed=float(((a<=300)|(r<=300)).mean()))
    record('v469_large',dict.fromkeys(VIEWS,items),CMD,'Original E5 large exact role-prefixed cosine',
           dict(seconds=float(src['seconds']),peak=float(src['peak']),scope='local embedding shards and retrieval'),details)
    print(details,flush=True)
    model=Evidence(src)
    key='v470_large'
    a=evaluate(key,model,CMD,'E5 large v1 on natural slate, grouped conditional slopes',bundle=True,
               peak=float(src['peak']),extra=details)
    if a['transfer']:
        transfer('v471_large_market',key,model,CMD,'Reprice the panel after adding E5 large v1')
        integrate()
if __name__=='__main__':
    with threadpool_limits(3):run()

"""Is the immutable prefix protecting valuable choices or blocking corrections?
Paired ablation uses identical offers and arbitration. All 4k labels are
excluded from proposal generation. A single exchange preserves status.
"""
import numpy as np,time
from threadpoolctl import threadpool_limits
from v522_benchmark import OUT,LOCAL,ROOT,DEV,VIEWS,record,champion,difference,ranks
from type_protection import transitions
from joint_ballot import support,T
from slate_likelihood import lookup as find
from choice_fusion import lookup
from passage_increment import cached_logits
from joint_readout import design,gather
CMD='python prefix_challenge.py'
D=ROOT/'v567_positions'
D.mkdir(exist_ok=True)
def incumbent(v):
    return np.load(OUT/'v562_restricted.npz')[v]

def witnesses():
    path=D/'evidence.npz'
    if not path.exists():
        z=np.load(T/'held.npz')
        idx=z['idx']
        p=gather(z['p'],idx)
        b=gather(z['base'],idx)
        h=cached_logits(p)
        dist=[];raw=[];status=[]
        for v,j,rows in zip(VIEWS,np.split(idx,2),np.split(p,2)):
            x=np.load(T/f'distance_False_{v}.npz')
            assert np.array_equal(x['head'],rows)
            dist.append(x['metric'])
            ch=np.load(ROOT/f'v529_views/channels_{v}.npz')
            assert np.array_equal(gather(ch['p'][DEV:],j),rows)
            raw.append(gather(ch['x'][DEV:],j))
            status.append(np.load(LOCAL/'witness.npz')[v+'_reference'][rows])
        avg=np.empty(50000)
        for j in range(4):
            ix=np.load(ROOT/f'v527_large/metric{j}.npz')['docs']
            avg[ix]=np.load(ROOT/f'v548_exposure/part{j}.npz')['avg']
        d=25*(np.vstack(dist)-.5*avg[p])
        j=np.load(ROOT/'v548_exposure/fits.npz')
        x=design(b,h,d,np.vstack(raw),j['avg'][p],j['beta'][-1])
        w=np.load(T/'dev.npz')['beta'][-1]
        direct=x[:,:,2:]@w[2:]
        # Verify the exact decomposition up to within-group intercepts.
        offset=gather(z['score'],idx)-x@w
        k=np.vstack(status)
        for group in (k,~k):
            span=np.where(group,offset,-np.inf).max(1)-np.where(group,offset,np.inf).min(1)
            assert span.max()<1e-5
        np.savez(path,p=p,semantic=direct,reader=h*w[1],k=k)
    return np.load(path)

def margins(v,ids,i,z,base,anchor,k):
    sl=slice(i*4000,(i+1)*4000)
    items=z['p'][sl]
    assert np.array_equal(k[items],z['k'][sl])
    post=support(v,ids,i)
    ref=np.load(ROOT/'v558_identity'/f'held_{v}.npz')
    scale,bias=np.load(ROOT/'v558_identity/v559_identity.npz')['beta']
    support_ref=lookup(items,ref['p'],ref['logits'][:,:,1])*scale+bias
    return measured(items,z['semantic'][sl],z['reader'][sl],base,anchor,k,post,support_ref)

def measured(items,direct,reader,base,anchor,k,post,support_ref):
    prob=find(items,post['u'],post['z'])
    known=find(items,post['u'],post['x'])>0
    p0=np.where(known,prob,np.nan)
    def diff(x):return x[:,None,:]-lookup(base,items,x)[:,:,None]
    inside=(items[:,:,None]==base[:,None,:]).any(2)
    live=(~inside[:,None,:])&(base==anchor)[:,:,None]&(k[base][:,:,None]==k[items][:,None,:])
    margin=np.minimum(diff(direct),diff(reader))
    margin=np.where(k[items][:,None,:],np.minimum(margin,diff(support_ref)),margin)
    gap=diff(p0)
    ok=live&(gap>0)&(margin>0)&np.isfinite(margin)
    value=np.where(ok,gap*(-np.expm1(-np.where(ok,margin,0.))),0.)
    return items,value

def choose(base,p,value,lock):
    out=base.copy()
    u=value[:,lock:]
    i=np.flatnonzero(u.max((1,2))>0)
    j,h=np.divmod(u[i].reshape(len(i),u.shape[1]*u.shape[2]).argmax(1),u.shape[2])
    out[i,j+lock]=p[i,h]
    assert ((out!=base).sum(1)<=1).all() and (out[:,:lock]==base[:,:lock]).all()
    assert (np.diff(np.sort(out,axis=1),axis=1)>0).all()
    return out

def change(g,a,b,k):
    i,j=np.where(a!=b)
    def counts(ok):return np.bincount(j[ok],minlength=10).tolist()
    return dict(vs562=difference(ranks(b,g),ranks(a,g)),trades=transitions(g,k,a,b),
                identities=counts(slice(None)),lost_slots=counts(a[i,j]==g[i]),new_slots=counts(b[i,j]==g[i]))

def run():
    keys=['v567_tail','v568_prefix']
    if all((OUT/(key+'.json')).exists() for key in keys):return
    ids,g,original,_=champion()
    t=time.perf_counter()
    z=witnesses()
    proposals={}
    for i,v in enumerate(VIEWS):
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        base=incumbent(v)
        proposals[v]=margins(v,ids,i,z,base,original[v],k)
    elapsed=time.perf_counter()-t
    for key,lock in zip(keys,(5,0)):
        t=time.perf_counter()
        pred={};info={}
        for v in VIEWS:
            k=np.load(LOCAL/'witness.npz')[v+'_reference']
            a=incumbent(v)
            pred[v]=choose(a,*proposals[v],lock)
            assert np.array_equal(k[a],k[pred[v]])
            info[v]=change(g,a,pred[v],k)
        record(key,pred,CMD,'Direct reader, E5 and posterior certificate with '+str(lock)+' immutable prefix positions',
            dict(seconds=elapsed+time.perf_counter()-t,scope='shared nominations, cached evidence and one assignment'),info)
        print(key,'vs562',[(s['vs562'],sum(s['identities'][:5])) for s in info.values()],flush=True)
if __name__=='__main__':
    with threadpool_limits(2):run()

"""Check whether marginal term frequencies discard residual information.
For each natural cold candidate, draw a subset of its strongest observations
with independent fair coins. What fraction of competitors explain that subset?
No target information in competitor choice or the precomputed signal."""
import time
import numpy as np
from scipy.special import softmax
from support_incidence import D,LINK,EDGES,design,sha,save,commit,threadpool_limits
from echo_pressure import V,slate,dest,read,record
from graph_inputs import key
from deep_route import lock

SIGNAL=D/'signal.npz'
DIAG=D/'signal.json'
class Index:
    def __init__(self):
        a=np.load(LINK)
        assert a['source']==sha(EDGES)
        self.keys,self.offset,self.pos,self.mask,self.q=(a[n] for n in ['keys','offset','pos','mask','q'])
        self.labels=np.load(EDGES)['score']
        self.bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1,bitorder='little').astype('f')
    def extract(self,q,p,k):
        ix=np.searchsorted(self.q,q)
        assert np.array_equal(self.q[ix],q)
        n=np.diff(self.pos)[ix]
        idx=np.searchsorted(self.keys,key(q,p)).clip(max=len(self.keys)-1)
        assert np.array_equal(self.keys[idx[~k]],key(q,p)[~k])
        loc=np.where(k,0,idx-self.pos[ix,None])
        assert (loc>=0).all() and (loc<n[:,None]).all()
        at=self.offset[ix,None,None]+n[:,None,None]*loc[:,:,None]+loc[:,None,:]
        m=self.mask[at]
        label=self.labels[idx]
        label[k]=0
        m[k]=0
        cover=np.diagonal(m,axis1=1,axis2=2)
        assert np.array_equal(self.bits[cover],label[:,:,:,0]>0)
        # Padded vertices have zero voting mass.
        return m,label

def statistics(m,k):
    bits=np.unpackbits(np.arange(256,dtype='u1')[:,None],axis=1,bitorder='little').astype('f')
    covered=np.diagonal(m,axis1=1,axis2=2)
    assert not (m&~covered[:,:,None]).any()
    # Accumulate masks directly. This compressed form also supports exact
    # future expectations under different retention rates per witness.
    r=np.arange(m.shape[0]*m.shape[1],dtype='i').reshape(k.shape)
    z=np.bincount((256*r[:,:,None]+m)[np.broadcast_to(~k[:,None,:],m.shape)],
                  minlength=k.size*256).reshape(*k.shape,256).astype('f')
    z/=(~k).sum(1)[:,None,None]
    mean=z@bits
    missing=bits[covered]-mean
    independent=-np.log1p(-.5*missing).sum(2)
    total=bits.sum(1)
    joint=total[covered]*np.log(2.)-np.log(z@(2.**total))
    # Joint support vs independent probabilities, positive for redundant observations.
    f=np.stack([independent,joint,independent-joint],2)
    f[k]=0
    assert np.isfinite(f).all()
    return f

def prepare():
    if SIGNAL.exists():
        assert np.load(SIGNAL)['source']==sha(LINK)
        return
    t=time.perf_counter()
    a=np.load(slate('race'))
    q,p,k=(a[x] for x in ('q','p','k'))
    rd=Index()
    x=np.zeros((*p.shape,3),'f')
    for i in range(0,len(q),56):
        sl=slice(i,i+56)
        m,label=rd.extract(q[sl],p[sl],k[sl])
        x[sl]=statistics(m,k[sl])
        if not i:
            j=np.flatnonzero(~k[0])[0]
            s=rd.bits[m[0,j,~k[0]]]
            # Explicit enumeration over 256 subsets.
            choices=rd.bits*(label[0,j,:,0]>0)
            share=(choices@(1-s).T==0).mean()
            assert np.isclose(-np.log(share),x[0,j,1],atol=2e-5)
    save(SIGNAL,x=x,source=sha(LINK),commit=commit(),seconds=time.perf_counter()-t)

def evaluate():
    g,_,tr,_,_=design()
    a=np.load(slate('race'))
    q,p,k=(a[x] for x in ('q','p','k'))
    assert np.array_equal(q,np.tile(tr,2))
    feats=np.load(SIGNAL)['x']
    z=np.load(dest('race'))
    assert sha(dest('race'))==read(dest('race').parent/'result.json')['race']['sha']
    positive=(p==g[q,None])&~k
    data={}
    for v,ix in zip(V,np.split(np.arange(len(q)),2)):
        entry={}
        for name,score in zip(('combined','duel'),z['values'][[0,-1]]):
            score=np.where(k,-np.inf,score)
            rank=(-score).argsort(1,kind='stable').argsort(1)+1
            for label,keep in [('all',~k),('boundary',(~k)&(rank>=6)&(rank<=50))]:
                t=ix[(keep[ix]&positive[ix]).any(1)]
                s=np.where(keep[t],score[t],-np.inf)
                w=softmax(s.astype(float),axis=1)
                x=feats[t]
                y=positive[t]
                # Separate temperature from information. Expected score vectors
                # for intercept-free cold choice, centered per request.
                base=np.where(np.isfinite(s),s,0)
                u=np.concatenate([base[:,:,None],x[:,:,[0,2]]],axis=2).astype(float)
                c=u-np.einsum('bi,bij->bj',w,u)[:,None,:]
                h=np.einsum('bi,bij,bik->jk',w,c,c)
                a=c[y]
                # Project the dependence signal off prior temperature and
                # independent support using geometry alone, without labels.
                residual=[]
                for j in range(3):
                    val=a[:,j]-a[:,:j]@np.linalg.solve(h[:j,:j],h[:j,j])
                    residual.append([float(val.mean()),float(val.std(ddof=1)/np.sqrt(len(val)))])
                entry[name+'_'+label]=dict(count=len(t),mean_se=residual)
                print(v,name,label,len(t),np.round(residual,5).ravel(),flush=True)
        data[v]=entry
    if DIAG.exists():assert read(DIAG)==data
    else:record(DIAG,data)
if __name__=='__main__':
    with threadpool_limits(2):
        prepare()
        evaluate()

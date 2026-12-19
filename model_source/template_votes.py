"""Count review support for observed and substituted slots. Per-request only.
Lookup tables are task-local. No answer filtering in construction."""
import time
import numpy as np
from scipy.special import softmax
from template_inventory import ROOT,FILE,FIELDS,V,REV,sha,unpack,save,D,threadpool_limits
from witness_mirror import path,design
from scope_decision import record,read
from bridge_embed import R
from scope_trial import matrix

TARGET=ROOT/'support.npz'
def key(q,p):return q[:,None].astype('i8')*50000+p
def training(i):
    for u in range(8):
        if u//2!=i:
            a=np.load(path(i,u))
            assert a['model']==sha(path(i,u).with_suffix('.pt'))
            yield tuple(a[t] for t in ('q','p','k','score'))

def packed(tr):
    ptr,w=unpack('review')
    q=matrix(ptr,w).astype(np.uint8)
    x=sum(q[j::5][tr]*(2**j) for j in range(5))
    assert x.data.max()<=31
    return x.toarray()

def process(codes,ij,model,tr):
    z=model
    src=z['source']
    prod=z['doc'][src]
    sort=prod.argsort(kind='stable')
    ptr=np.r_[0,np.bincount(prod,minlength=50000).cumsum()]
    original=z['term'][src][sort]
    alt=z['other'][sort]
    group=z['frame'][src][sort]
    template=z['context'][:,None]>>np.array([45,30,15,0])
    template=(template & 32767).astype('i')
    idf=np.log(50001./(1+z['df'])).astype('f')
    high=np.minimum(idf[original],idf[alt])
    flag=z['title'][group]
    table=np.array([int(x).bit_count() for x in range(32)],'i')
    # The alternative cannot be elsewhere on this listing, by construction.
    values=[]
    for first in range(0,len(ij),18000):
        sl=ij[first:first+18000]
        who=np.searchsorted(tr,sl//50000)
        p=sl%50000
        start,end=ptr[p],ptr[p+1]
        count=end-start
        at=np.repeat(np.arange(len(sl)),count)
        r=np.arange(len(at))+np.repeat(start-count.cumsum()+count,count)
        q=who[at]
        x=codes[q,original[r]]
        y=codes[q,alt[r]]
        keep=(x>0)|(y>0)
        at,q,r,x,y=[v[keep] for v in (at,q,r,x,y)]
        context=template[group[r]]
        anchors=codes[q[:,None],context]
        salience=np.where(anchors!=0,idf[context],0.)
        both=salience.max(1)
        features=[]
        for a,b in [(x,y),(y,x)]:
            # A missing value is neither agreement nor conflict. Require the
            # same review to carry both the value and a contextual clue.
            supports=(anchors&a[:,None])!=0
            confirmed=np.where(supports,idf[context],0.).max(1)
            live=(a!=0)&(b==0)
            mass=high[r]*live
            for evidence in [mass,mass*flag[r],mass*table[a],mass*both,mass*confirmed,
                             mass*(supports.sum(1)>=2),idf[original[r] if a is x else alt[r]]*((x!=0)&(y!=0))]:
                col=np.zeros(len(sl),'f')
                np.maximum.at(col,at,evidence)
                features.append(col)
        features.append(np.log1p(count))
        values.append(np.stack(features,1).astype('f'))
    return np.vstack(values)

def prepare():
    if TARGET.exists():return
    t=time.perf_counter()
    g,f,tr,b,h=design()
    z=np.load(FILE)
    assert z['rev']==REV and z['inputs'].tolist()==[sha(D/(field+'.npz')) for field in FIELDS+('store',)]
    keys=[]
    for i in range(4):
        keys.extend(key(q,p)[~k] for q,p,k,s in training(i))
    for folder in ('oof_race','linked_memory'):
        a=np.load(R/folder/'slate_train.npz')
        keys.append(key(a['q'],a['p'][:,:50])[~a['k'][:,:50]])
    rows=np.unique(np.concatenate(keys))
    assert np.all(np.isin(rows//50000,tr))
    x=process(packed(tr),rows,z,tr)
    assert np.isfinite(x).all()
    elapsed=time.perf_counter()-t
    save(TARGET,keys=rows,x=x,source=sha(FILE),review=sha(D/'review.npz'),seconds=elapsed)
    print('scored',len(rows),'sec',round(elapsed,2),flush=True)

def lookup(q,p,k):
    z=np.load(TARGET)
    assert z['source']==sha(FILE) and z['review']==sha(D/'review.npz')
    keys=key(q,p)[~k]
    ix=np.searchsorted(z['keys'],keys)
    assert np.array_equal(z['keys'][ix],keys)
    out=np.zeros((*p.shape,z['x'].shape[1]),'f')
    out[~k]=z['x'][ix]
    return out

def screen():
    dest=ROOT/'probe.json'
    if dest.exists():return read(dest)
    g,f,tr,b,h=design()
    blocks=[]
    for i in range(4):
        blocks.extend(u for u in training(i) if (b[u[0][0]]+1)%4==i)
    q,p,k,s=(np.concatenate(v) for v in zip(*blocks))
    truth=p==g[q,None]
    take=(truth&~k).any(1)
    assert np.unique(q[take]).size==take.sum() and np.array_equal(np.unique(q),tr)
    q,p,k,s,y=[a[take] for a in (q,p,k,s,truth)]
    x=lookup(q,p,k)
    w=softmax(np.where(k,-np.inf,s),axis=1)
    def centered(x):return x-(w[:,:,None]*x).sum(1,keepdims=True)
    def grad(z,control):
        m=np.sqrt(w.reshape(-1,1))
        x=centered(z)
        u=centered(control).reshape(len(m),-1)
        beta=np.linalg.lstsq(u*m,x.reshape(len(m),-1)*m,rcond=1.e-5)[0]
        v=(x-u.reshape(*s.shape,-1)@beta)[y]
        return (v.sum(0)/np.linalg.norm(v,axis=0).clip(1.e-5)).astype(float).tolist()
    out={'n':len(q),'gradient':grad(x,s[:,:,None]),
         'conditional':grad(x[:,:,[4,5,11,12]],np.dstack([s,x[:,:,[0,1,2,3,7,8,9,10,14]]]))}
    r=(-s).argsort(1,kind='stable').argsort(1)+1
    mid=(r[y]>=21)&(r[y]<=50)
    previous=r[y]<=10
    near=np.where(~k&~y,abs(s-s[y,None]),np.inf)
    for name,a in [('direct',0),('both_reviews',3),('same_review',4),('two_anchors',5)]:
        delta=x[:,:,a]-x[:,:,a+7]
        active=(near.min(1)<.2)&(r[y]>=6)
        step=delta[y]-delta[np.arange(len(q)),near.argmin(1)]
        nonzero=active&(step!=0)
        good=(((r<=10)&~k)&(delta<delta[y,None])).any(1)
        risk=(((r>10)&~k)&(delta>delta[y,None])).any(1)
        # Upper bound for a positive adjustment in this single direction.
        info=[int(nonzero.sum()),int((nonzero&(step>0)).sum()),int((mid&good).sum()),
              int((~previous&good).sum()),int((previous&risk).sum())]
        out[name]=info
        print(name,info)
    print('score',np.round(out['gradient'],2),'conditional',np.round(out['conditional'],2))
    return record(dest,out)
if __name__=='__main__':
    with threadpool_limits(3):prepare();screen()

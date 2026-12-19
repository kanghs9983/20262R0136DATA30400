"""Recover the two ladders of ten marginal alternatives before seeing labels.
Role odds were priced on 300 pre-graph products, whereas membership is
decided on graph output and up to 64 additional memory nominations."""
import sys,time
import numpy as np
from scipy.special import logsumexp
import donor_link as other
import continuation_duel as reader
from graph_full_run import base
from whole_admit import checkpoint,arrays,cache,TARGET
from donor_seats import model,prepare,decide,take,DEST
from support_result import R,ROUTES,V,slate,read,sha,design,threadpool_limits
from deep_train import commit,save

D=R/'marginal_competition'
D.mkdir(exist_ok=True)
def file(n):return D/(n+'.npz')
def inputs(n):
    return [sha(f) for f in [slate(n),reader.dest(n),DEST,TARGET,
            *[model(i) for i in range(4)],*[checkpoint(i) for i in range(4)],
            *[cache(v) for v in V]]]
def first(x):return np.argsort(-x,1,kind='stable')[:,:10]
def scaled(x):
    return x-logsumexp(x,axis=1,keepdims=True)

def ladders(p,k,s,post,n,x,m):
    cold=np.where(~k,s,-np.inf).astype('d')
    revised=np.where(~k,post,-np.inf).astype('d')
    assert np.array_equal(post[k],s[k])
    warm=np.where(k,s,-np.inf).astype('d')
    # Same relative likelihood as whole_admit, in units of the full
    # incumbent warm mass. Adding a new item must not decrease the odds
    # of an existing warm product against an unchanged cold product.
    inside=scaled(m['temp']*(warm-warm.max(1,keepdims=True)))
    a=m['coef'][1]
    outside=((x-m['center'])/m['scale']).clip(-5,5)@a[1:]+a[0]
    allw=np.c_[inside,outside]
    wi=first(allw)
    ci=first(revised)
    w=take(np.c_[p,n],wi)
    c=take(p,ci)
    assert not take(k,ci).any() and np.isfinite(take(allw,wi)).all()
    wx=take(allw,wi)-take(inside,first(inside))
    cx=take(scaled(revised),ci)-take(scaled(cold),first(cold))
    assert wx.min()>=-1.e-10 and np.isfinite(cx).all()
    return w,c,wx,cx

def freeze(n,verify):
    start=time.perf_counter()
    raw=np.load(reader.dest(n))
    assert raw['names'].tolist()==reader.NAMES and sha(reader.dest(n))==read(reader.REPORT)[n]['sha']
    assert raw['proof'].tolist()==reader.proof(n)
    data=np.load(slate(n))
    q,p,k=[data[t] for t in ('q','p','k')]
    g,f,tr,b,h=design()
    assert np.array_equal(q,np.tile(tr,2)) and np.array_equal(q,raw['q'])
    post=raw['values'][-1]
    pred=raw['pred'][-1]
    warm=raw['active']
    s=np.full(p.shape,np.nan,'f')
    if n=='link':
        l,r,t,s,_=other.link()
        assert all(np.array_equal(x,y) for x,y in zip((q,p,k),(l,r,t)))
    else:
        for i in range(4):
            use=b[q]==i
            s[use]=base(i,q[use],p[use])[1]
    pieces={}
    for v,idx in zip(V,np.split(np.arange(len(q)),2)):
        tab=other.pack(v)
        a=np.load(cache(v))
        support=a['keys'],a['values']
        for i in range(4):
            old=dict(np.load(model(i)))
            m=dict(np.load(checkpoint(i)))
            assert not (b[old['q']]==i).any()
            for u,part in arrays(i,v,support):
                if u//2!=i:continue
                r=idx[h[q[idx]]==u]
                assert np.array_equal(part[0],q[r])
                block=dict(q=q[r],p=p[r],k=k[r],s=s[r])
                *_,d,x,c=prepare(block,tab)
                odds=decide(old,d,x,c)[2]
                assert np.array_equal((odds>0).sum(1),warm[r].sum(1))
                new=other.admissions(**block,n=part[4],x=part[5])
                args=(p[r],k[r],s[r],post[r],new[4],new[5])
                w,c,wx,cx=ladders(*args,m)
                for z,y in zip(ladders(*(t[:1] for t in args),m),(w,c,wx,cx)):
                    np.testing.assert_allclose(z,y[:1],rtol=1e-6,atol=1e-6)
                for z,mask in [(w,warm[r]),(c,~warm[r])]:
                    rows,cols=np.where(mask)
                    assert np.array_equal(z[rows,mask.cumsum(1)[rows,cols]-1],pred[r][rows,cols])
                for name,value in dict(w=w,c=c,wx=wx,cx=cx,odds=odds).items():
                    if name not in pieces:pieces[name]=np.empty((len(q),10),dtype=value.dtype)
                    pieces[name][r]=value
    assert (np.diff(np.sort(np.c_[pieces['w'],pieces['c']],axis=1),axis=1)>0).all()
    evidence=inputs(n)
    if file(n).exists():
        z=np.load(file(n))
        assert z['proof'].tolist()==evidence
        for key,value in pieces.items():np.testing.assert_array_equal(z[key],value)
    else:
        assert not verify
        save(file(n),**pieces,q=q,proof=evidence,seconds=time.perf_counter()-start,commit=commit())
    print('restored',n,len(q),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    with threadpool_limits(2):
        for n in ROUTES:freeze(n,'--verify' in sys.argv)

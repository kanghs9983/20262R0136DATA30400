"""Freeze the same conditional choice policy on both competing readers.
Use the previous owners of the ten positions as the presentation order.
No gold labels or information from other queries enter selection."""
import numpy as np
import sys,time
from marginal_panel import (D,reader,file,inputs,sha,slate,first,take,scaled,base,other,
                            arrays,cache,save,commit,design,V,ROUTES,threadpool_limits)
from marginal_fit import provenance,fitted,describe

TAGS=['combined','duel_tail','direct_update','joint_pre','joint_final']
LOCK=D/'frozen.npz'
def proof():
    return [sha(p) for p in (*map(file,ROUTES),*map(reader.dest,ROUTES),*map(fitted,range(4)))]

def place(w,c,active,sizes):
    rank=active.cumsum(1)
    both=(~active).cumsum(1)
    # Retain all earlier positions per role. Turn just the last excess
    # positions into positions for the other role, keeping old occupants.
    n=sizes[:,None]
    mask=np.where(active,rank<=n,both>10-n)
    assert np.array_equal(mask.sum(1),sizes)
    def populate(group,old,src):
        r,j=np.where(group)
        order=np.where(old,(group&old).cumsum(1),
            (group&~old).cumsum(1)+(group&old).sum(1,keepdims=True))
        result[r,j]=src[r,order[r,j]-1]
    result=np.full_like(w,-1)
    populate(mask,active,w)
    populate(~mask,~active,c)
    assert result.min()>=0 and (np.diff(np.sort(result,axis=1),axis=1)>0).all()
    return result

def choose(block,outside,x,tab,m,post,active):
    p,k,s=[block[t] for t in ('p','k','s')]
    base,ext=describe(block,x,tab)
    delta=((base-m['mu'])/m['sd']).clip(-5,5)
    absolute=m['inner'][0]+delta@m['inner'][1:]
    innovation=((ext-m['center'])/m['scale']).clip(-5,5)
    external=m['extra'][0]+innovation@m['extra'][1:]
    tw,tc=m['temp']
    within=scaled(tw*np.where(k,s.astype(float),-np.inf))
    all_warm=absolute[:,None]+np.c_[within,external]
    w=first(all_warm)
    ids=take(np.c_[p,outside],w)
    warm=take(all_warm,w)
    def cold(t):
        c=scaled(tc*np.where(~k,t.astype(float),-np.inf))
        j=first(c)
        return take(p,j),take(c,j)
    _,pre=cold(s)
    lack,final=cold(post)
    out=[]
    for costs in (pre,final):
        # In both arms the actual occupants reflect the final graph order.
        # Only the marginal probability used for that position differs.
        d=warm-costs[:,::-1]
        assert (np.diff(d,axis=1)<=1.e-8).all()
        n=(d>0).sum(1)
        out.append(place(ids,lack,active,n))
        expected=np.c_[ids,lack]
        ix=first(np.c_[warm,costs])
        # Check against sorting both sources together except at exact ties.
        strict=(abs(d)>1.e-8).all(1)
        assert np.array_equal(np.sort(out[-1][strict],1),np.sort(take(expected,ix)[strict],1))
    return np.stack(out)

def run(name):
    t=time.perf_counter()
    panels=np.load(file(name))
    assert panels['proof'].tolist()==inputs(name)
    graph=np.load(reader.dest(name))
    parent=graph['pred'][[0,-1]]
    post=graph['values'][-1]
    active=graph['active']
    q=panels['q']
    assert np.array_equal(q,graph['q'])
    w,c=panels['w'],panels['c']
    assert np.array_equal(place(w,c,active,active.sum(1)),parent[-1])
    update=panels['odds']+panels['wx']-panels['cx'][:,::-1]
    size=np.c_[np.zeros(len(q)),update.cumsum(1)].argmax(1)
    direct=place(w,c,active,size)
    g,_,tr,b,h=design()
    if name=='race':
        src=np.load(slate(name))
        p,k=src['p'],src['k']
        s=np.full(p.shape,np.nan,'f')
        for i in range(4):
            use=b[q]==i
            s[use]=base(i,q[use],p[use])[1]
    else:
        rows,p,k,s,_=other.link()
        assert np.array_equal(q,rows)
    assert np.array_equal(post[k],s[k])
    joint=np.full((2,*w.shape),-1,'i')
    for v,idx in zip(V,np.split(np.arange(len(q)),2)):
        tab=other.pack(v)
        a=np.load(cache(v))
        support=a['keys'],a['values']
        for i in range(4):
            m=dict(np.load(fitted(i)))
            assert m['proof'].tolist()==provenance(i) and not np.isin(g[m['q']],g[tr[b[tr]==i]]).any()
            for u,part in arrays(i,v,support):
                if u//2!=i:continue
                r=idx[h[q[idx]]==u]
                assert np.array_equal(q[r],part[0])
                block=dict(q=q[r],p=p[r],k=k[r],s=s[r])
                new=other.admissions(**block,n=part[4],x=part[5])
                args=new[4],new[5]
                joint[:,r]=choose(block,*args,tab,m,post[r],active[r])
                one=choose({k:v[:1] for k,v in block.items()},*(j[:1] for j in args),tab,m,post[r[:1]],active[r[:1]])
                assert np.array_equal(one[:,0],joint[:,r[0]])
    assert joint.min()>=0
    return np.concatenate([parent,direct[None],joint]),time.perf_counter()-t

def freeze(verify):
    data={}
    times=[]
    for name in ROUTES:
        data[name],seconds=run(name)
        times.append(seconds)
        print(name,round(seconds,1),'changed',np.any(np.sort(data[name],2)!=np.sort(data[name][1],1),2).sum(1),flush=True)
    if LOCK.exists():
        old=np.load(LOCK)
        assert old['tags'].tolist()==TAGS and old['proof'].tolist()==proof()
        for n in ROUTES:assert np.array_equal(old[n],data[n])
    else:
        assert not verify
        save(LOCK,**data,proof=proof(),tags=TAGS,commit=commit(),seconds=times)
if __name__=='__main__':
    with threadpool_limits(2):freeze('--verify' in sys.argv)

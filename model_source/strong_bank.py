"""Materialize independent memory panels before scoring. No competition between requests."""
import time,json
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import normalize
from arena_input import R,L,D as OLD,N,M,K,SEED,VIEWS,split,threadpool_limits,verified,sha
from arena_teacher import assignments
from local_history import SLOTS
from local_witness import bank,aggregate,amounts
from local_reference_search import retrieve,attributes
from dual_bank import scored_pairs

D=R/'strong_reconstruction'
D.mkdir(exist_ok=True)
EXTRA=32
def save(name,**v):
    path=D/(name+'.npz')
    assert not path.exists()
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**v)
    tmp.rename(path)

def design():
    g,f=split()
    tr,b=assignments(f)
    rng=np.random.default_rng(SEED+311)
    strata=np.full(M,-1)
    for j in range(4):
        rows=tr[b[tr]==j]
        strata[rows]=2*j+rng.permutation(len(rows))%2
    strata[f==3]=8
    strata[f==4]=9
    return g,f,tr,b,strata

def markets(view):
    g,f,tr,b,h=design()
    for group in range(10):
        q=np.where(h==group)[0]
        if group<8:base=np.where((f==0)|((f<3)&(b!=group//2)))[0]
        else:base=np.arange(N) if group==9 else np.where(f<3)[0]
        # Availability assigned before querying. Keep both development banks exactly as archived.
        seed=304310 if group==9 else SEED+912+group
        perm=np.random.default_rng(seed).permutation(q)
        active=np.array_split(perm,2)[VIEWS.index(view)]
        assert not np.isin(q,base).any()
        ref=np.sort(np.r_[base,active])
        if group==9:
            known=np.load(R/f'v310_exchange/dev_{view}.npz')['known']
            assert np.array_equal(np.sort(g[ref]),np.flatnonzero(known))
        if group<8:
            assert (f[ref]<3).all()
            assert not np.intersect1d(ref,np.where(h==(group^1))[0]).size
        yield group,q,ref

def prepare(dest=D,iterator=markets):
    digest=verified()
    assert not np.load(R/'v319_cohorts/dups.npy')[:M].any()
    g,f,tr,b,h=design()
    a=np.load(R/'v332_family/local.npz')
    assert np.array_equal(g,a['g'][:M])
    meta,dig,vec=a['meta'][:M],a['digest'][:M],a['vec'][:M].astype('f')
    B=bank()[:5*M]
    p0=np.load(OLD/'gallery.npz')['p']
    judge=lgb.Booster(model_file=str(OLD/'bank_donor.txt'))
    for view in VIEWS:
        l,r=SLOTS[view]
        assert not set(l)&set(r)
        donors=np.where(f==0)[0]
        df=B[(donors[:,None]*5+np.array(r)).ravel()].getnnz(axis=0)
        n=len(donors)*3
        idf=np.log((n+1)/(df+.5)).astype('f')
        x,y=[aggregate(B,s,df>.06*n) for s in (l,r)]
        xx,yy=amounts(x,idf),amounts(y,idf)
        def scale(a):
            w=a.copy()
            w.data=np.sqrt(w.data*idf[w.indices])
            return w
        wx,wy=scale(x),scale(y)
        sx,sy=normalize(wx),normalize(wy)
        for h0,q,ref in iterator(view):
            tag=f'{view}{h0}'
            if (dest/(tag+'.npz')).exists():continue
            t=time.perf_counter()
            idx=np.full(50000,-1,'i')
            idx[g[ref]]=ref
            rank=retrieve(wx,wy,q,ref,meta[q][:,l,0],meta[ref][:,r,0])[0]
            # Only fresh retrieved items can extend a catalog slate. Mask any duplicate padding.
            ids=g[rank]
            fresh=~(ids[:,:,None]==p0[q,None,:]).any(2)
            take=np.argsort(~fresh,axis=1,kind='stable')[:,:EXTRA]
            p=np.column_stack([p0[q],np.take_along_axis(ids,take,1)])
            valid=np.c_[np.ones((len(q),K),bool),np.take_along_axis(fresh,take,1)]
            mapped=idx[p]
            known=(mapped>=0)&valid
            i,j=np.where(known)
            out=np.zeros((*p.shape,8),'f')
            for k in range(0,len(i),8192):
                u,v=i[k:k+8192],j[k:k+8192]
                a1,a2=q[u],mapped[u,v]
                assert not (dig[a1][:,l,None]==dig[a2][:,None,r]).any()
                raw,adj=scored_pairs(a1,a2,sx,sy,meta,l,r)
                feats=attributes(x,y,a1,a2,idf,xx,yy,meta,l,r,raw,adj)
                s=judge.predict(feats,num_threads=4,raw_score=True)
                sim=vec[a1][:,l]@vec[a2][:,r].transpose(0,2,1)
                prox=np.abs(meta[a1][:,l,0][:,:,None]-meta[a2][:,r,0][:,None,:])
                out[u,v]=np.column_stack([s,raw,adj,sim.max((1,2)),sim.mean((1,2)),
                    sim.max(2).min(1),np.log1p(prox.min(2)).mean(1),feats[:,9]])
            assert np.isfinite(out).all()
            elapsed=time.perf_counter()-t
            save(str(dest.relative_to(D)/tag),q=q,p=p,bank=ref,valid=valid,known=known,x=out,secs=elapsed)
            print(tag,len(q),len(ref),round(elapsed,1),flush=True)
    (dest/'sources.json').write_text(json.dumps(dict(v649=digest,donor=sha(OLD/'bank_donor.txt'),
        catalog=sha(OLD/'gallery.npz'),judges=[sha(OLD/f'base{j}.txt') for j in range(4)])),encoding='utf8')
if __name__=='__main__':
    with threadpool_limits(3):prepare()

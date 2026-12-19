"""v265. Cross-review surprise on disjoint reference slots, including out-of-catalog vocabulary."""
import time
import numpy as np
from scipy import sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from local_history import OUT,N,H,SLOTS,inputs,reference
from main import records
from pathlib import Path

def bank():
    out=OUT/'reviewhash.npz'
    if not out.exists():
        layout=np.load(OUT/'layout.npz')['qids']
        raw={x['query_id']:x for x in records(Path('data/train_gold.json'))}
        extra,=set(raw)-set(layout)
        rows=[raw[k] for k in [*layout,extra]]
        v=HashingVectorizer(n_features=2**22,ngram_range=(1,2),binary=True,alternate_sign=False,
                            norm=None,dtype=np.float32,token_pattern=r"(?u)\b[a-z0-9][a-z0-9.-]+\b")
        b=v.transform(r['text'] for x in rows for r in x['reviews'])
        b.sort_indices()
        sp.save_npz(out,b,compressed=False)
    return sp.load_npz(out)

def aggregate(b,slots,common):
    x=sum(b[i::5] for i in slots).tocsr()
    x.data[common[x.indices]]=0
    x.eliminate_zeros()
    x.sort_indices()
    return x

def amounts(x,weight):
    v=x.copy()
    v.data=weight[v.indices]
    return np.maximum(1.,v.sum(1).A1)

def pair(x,y,ix,iy,idf,xx,yy):
    # ix and iy are document positions, never feature values.
    a=x[ix]
    b=y[iy]
    b.data=b.data*4+1
    match=a.multiply(b).tocsr()
    freq=match.data.astype('i')
    nq=freq%4
    nr=freq//4//nq
    assert (nq>0).all() and (nq<=2).all() and (nr<=3).all()
    u=idf[match.indices]
    owner=np.repeat(np.arange(len(ix)),np.diff(match.indptr))
    def total(values):
        return np.bincount(owner,weights=values,minlength=len(ix))
    def best(values):
        z=np.zeros(len(ix),'f')
        np.maximum.at(z,owner,values)
        return z
    mass=total(u)
    # Subtract a multiplicity correction for both sides before using a rare coincidence.
    expected=np.log(np.maximum(1,np.diff(a.indptr)*np.diff(b.indptr)))
    surprise=np.maximum(u-expected[owner]*.5,0)
    count=nq*nr
    features=[np.diff(match.indptr),mass,total(u*u),best(u),total(u*count),best(u*count),
              mass/xx[ix],mass/yy[iy],mass/np.sqrt(xx[ix]*yy[iy]),total(surprise),best(surprise),
              total(surprise*count),best(surprise*count)]
    for keep in (nq>1,nr>1,(nq>1)&(nr>1),nr==3):
        features.extend([total(keep*u),best(keep*u)])
    return np.column_stack(features).astype('f')

def build():
    start=time.perf_counter()
    g,_,digest=inputs()
    b=bank()
    df=b[:N*5].getnnz(axis=0)
    # Fit-only marginal frequency of reviews, with no product links or labels.
    idf=np.log((5*N+1)/(df+.5)).astype('f')
    for view,(l,r) in SLOTS.items():
        x,y=[aggregate(b,slots,df>.12*5*N) for slots in [l,r]]
        xx,yy=amounts(x,idf),amounts(y,idf)
        assert set(l).isdisjoint(r)
        for name,train in [('fit',True),('eval',False)]:
            path=OUT/(f'witness_{view}_{name}.npz')
            if path.exists():continue
            q,inv=reference(view,g,train)
            p=np.load(OUT/('bands_'+name+'.npz'))['pool']
            row,col=np.where(inv[p]>=0)
            i,j=q[row],inv[p[row,col]]
            dup=(digest[i][:,l,None]==digest[j][:,None,r]).any((1,2))
            if train:assert (i<N).all() and (j<N).all()
            z=np.vstack([pair(x,y,i[a:a+4096],j[a:a+4096],idf,xx,yy)
                         for a in range(0,len(row),4096)])
            assert np.isfinite(z).all()
            z[dup]=np.nan
            np.savez(path,row=row.astype('i'),col=col.astype('i'),x=z,duplicates=dup.sum(),
                     seconds=time.perf_counter()-start)
            print(view,name,z.shape,int(dup.sum()),round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':build()

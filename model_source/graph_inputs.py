"""Per-review edges on the natural, label-blind lists. No gallery pruning."""
import time
import numpy as np
from bridge_embed import read, R, save, threadpool_limits
from scope_trial import matrix
from template_votes import TARGET, packed, key
from scope_data import D, verified, unpack, sha, design
from witness_tensor import FILE as RECEIPT

ROOT=R/'review_graph'
ROOT.mkdir(exist_ok=True)
CAT=RECEIPT.parent/'catalog.npy'
FILE=ROOT/'edges.npz'

def origin():
    receipt=verified()
    r=np.load(RECEIPT)
    assert r['receipt']==receipt and r['catalog']==sha(CAT)
    return [str(receipt),sha(CAT),sha(TARGET)]+[sha(D/(x+'.npz')) for x in
        ('review','title','features','description','store')]

def support(table,codes,items,who):
    table=table.tocsr()
    table.sum_duplicates()
    table.data.fill(1)
    df=np.bincount(table.indices,minlength=30522)
    weight=np.log(50001./(df+1)).astype('f')
    out=np.zeros((len(items),5,3),'f')
    for first in range(0,len(items),9000):
        sl=slice(first,first+9000)
        t=table[items[sl]]
        n=t.shape[0]
        row=np.repeat(np.arange(n),np.diff(t.indptr))
        mass=weight[t.indices]
        total=np.bincount(row,mass,n).clip(1.)
        bit=codes[who[sl][row],t.indices]
        for j in range(5):
            use=(bit&(1<<j))!=0
            v=mass[use]
            rid=row[use]
            hit=np.bincount(rid,v,n)
            out[sl,j,0]=np.log1p(hit)
            out[sl,j,1]=hit/total
            np.maximum.at(out[sl,j,2],rid,v)
    return out

def extract(keys,*,subset=None):
    g,f,tr,b,h=design()
    if subset is not None:
        assert np.array_equal(subset,np.flatnonzero(f==3))
        tr=subset
    q,p=keys//50000,keys%50000
    who=np.searchsorted(tr,q)
    assert np.array_equal(tr[who],q)
    codes=packed(tr)
    features=[]
    for fields in [('title',),('features','description','store')]:
        doc=sum(matrix(*unpack(x)) for x in fields)
        features.append(support(doc,codes,p,who))
    del codes,doc
    # Review centering sees the disjoint donor fold only.
    a=read()[0]
    donor=np.flatnonzero(f==0)
    assert not np.isin(g[donor],g[tr]).any()
    a=a[tr]-a[donor].mean((0,1))
    a/=np.linalg.norm(a,axis=2,keepdims=True).clip(1.e-6)
    d=np.load(CAT).astype('f')
    z=np.empty((len(p),5,2),'f')
    for lo in range(0,len(p),2048):
        sl=slice(lo,lo+2048)
        z[sl]=np.einsum('bjd,bkd->bjk',a[who[sl]],d[p[sl]])
    x=np.concatenate([z,*features],axis=2)
    assert np.isfinite(x).all() and x.shape==(len(keys),5,8)
    return x

def prepare():
    if FILE.exists():return
    start=time.perf_counter()
    proof=origin()
    keys=np.load(TARGET)['keys']
    x=extract(keys)
    sec=time.perf_counter()-start
    save(FILE,keys=keys,x=x,proof=proof,seconds=sec)
    print('cached pairs',len(keys),'seconds',round(sec,1),flush=True)

if __name__=='__main__':
    with threadpool_limits(3):prepare()

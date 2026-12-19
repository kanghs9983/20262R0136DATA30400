"""Recompute the six semantic graph's lexical inputs. All three arms
share exactly the same claim sets, terms, and ordinary catalog evidence."""
import time
import numpy as np
from citation_law import (D,LAW,EDGES,matrix,unpack,design,sha,lineage,commit,save,threadpool_limits)

CACHE=D/'binding.npz'
def fields(keys,weights):
    g,f,tr,_,_=design()
    who,p=np.divmod(keys,50000)
    assert np.array_equal(np.unique(who),tr)
    queries=matrix(*unpack('review')).astype('i')
    words=sum(queries[j::5]*(1<<j) for j in range(5)).tocsr()
    out=np.empty((len(keys),3,5,6),'f')
    for i,names in enumerate((('title',),('features','description','store'))):
        doc=sum(matrix(*unpack(name)) for name in names).tocsr()
        doc.data.fill(1.)
        w=weights[i]
        assert w.shape==(3,30522)
        denom=np.maximum(1,doc@w.T)
        for j in range(0,len(keys),8192):
            sl=slice(j,j+8192)
            hit=doc[p[sl]].multiply(words[who[sl]]).tocsr()
            rows=np.repeat(np.arange(hit.shape[0]),np.diff(hit.indptr))
            code=hit.data.astype('i')
            for l in range(5):
                use=(code&(1<<l))!=0
                rid=rows[use]
                m=hit.shape[0]
                for s,x in enumerate(w[:,hit.indices[use]]):
                    mass=np.bincount(rid,x,minlength=m)
                    high=np.zeros(m,'f')
                    np.maximum.at(high,rid,x)
                    out[sl,s,l,i*3:i*3+3]=np.stack([np.log1p(mass),mass/denom[p[sl],s],high],1)
        print('field',i,flush=True)
    return out

def run():
    a=np.load(LAW)
    assert a['proof'].tolist()==lineage()
    if CACHE.exists():
        assert np.load(CACHE)['law']==sha(LAW)
        return
    start=time.perf_counter()
    keys=np.load(EDGES)['keys']
    x=fields(keys,a['fields'])
    assert np.isfinite(x).all()
    save(CACHE,x=x,law=sha(LAW),keys=keys,commit=commit(),seconds=float(a['seconds'])+time.perf_counter()-start)
    print('full lexical inputs',len(keys),'seconds',round(time.perf_counter()-start,1))
if __name__=='__main__':
    with threadpool_limits(2):run()

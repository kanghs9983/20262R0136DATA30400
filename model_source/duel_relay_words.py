"""Recreate the lexical part of the v649 duel inside training folds.
The historic tensors, panel selection, teacher and prices are not inputs.
Keep the full posting list when deciding whether an opponent has a term.
"""
import time
import numpy as np
from scipy.sparse import csr_matrix
from donor_tail import EDGES as BEFORE, lineage, sha, design, save, commit, threadpool_limits
from graph_inputs import unpack,origin
from bridge_embed import R

D=R/'duel_relay'
D.mkdir(exist_ok=True)
EDGES=D/'terms.npz'
WIDTH=8
VOC=30522
def inputs():return [sha(BEFORE),*origin()]

def index(name,rows=None):
    ptr,w=unpack(name)
    # Separate fields and reviews before forming adjacent phrases.
    u=np.repeat(np.arange(len(ptr)-1,dtype='i'),np.diff(ptr))
    if rows is not None:
        use=np.isin(u//5,rows)
        u,w=u[use],w[use]
    same=u[1:]==u[:-1]
    pair=(w[:-1].astype('i')*VOC+w[1:]+VOC)[same]
    return np.r_[u,u[:-1][same]],np.r_[w.astype('i'),pair]

def catalogs(tr):
    # Index only terms present on both sides. No document count comes
    # from the reviews and there is no association across queries.
    u,t=index('review',tr)
    terms,inv=np.unique(t,return_inverse=True)
    def mat(a,i,n):
        m=csr_matrix((np.ones(len(a),'i'),(a,i)),shape=(n,len(terms)))
        m.data.fill(1)
        return m
    n=int(u.max())+1
    r=mat(u,inv,(n+4)//5*5)
    q=sum(r[j::5]*(1<<j) for j in range(5)).tocsr()
    assert q.data.max()<=31
    doc=None
    for name,code in zip(['title','store','features','description'],[1,2,4,8]):
        row,t=index(name)
        i=np.searchsorted(terms,t).clip(max=len(terms)-1)
        use=terms[i]==t
        f=mat(row[use],i[use],50000)*code
        doc=f if doc is None else doc+f
    doc=doc.tocsr()
    df=np.bincount(doc.indices,minlength=len(terms))
    idf=np.log(50001./(df+1)).astype('f')
    doc.data[df[doc.indices]>10000]=0
    doc.eliminate_zeros()
    q.sort_indices();doc.sort_indices()
    return q,doc,terms,idf

def build():
    if EDGES.exists():
        assert np.load(EDGES)['inputs'].tolist()==inputs()
        return
    start=time.perf_counter()
    g,f,tr,b,h=design()
    src=np.load(BEFORE)
    assert src['sources'].tolist()==lineage()
    keys=src['keys']
    rows,p=np.divmod(keys,50000)
    assert np.isin(rows,tr).all() and not np.isin(p,g[f==0]).any()
    q,doc,vocab,idf=catalogs(tr)
    # Bit-packing keeps field and distinct review support recoverable.
    q.data=1+16*(q.data-1)
    pop=np.array([int(i).bit_count() for i in range(32)])
    score=np.zeros((len(keys),WIDTH,4),'u1')
    term=np.zeros((len(keys),WIDTH),'i')
    counts=[];posts=[]
    for startrow in range(0,len(keys),12000):
        sl=slice(startrow,startrow+12000)
        m=q[rows[sl]].multiply(doc[p[sl]]).tocsr()
        m.sort_indices()
        counts.append(np.diff(m.indptr));posts.append(m.indices+1)
        field=m.data%16
        codes=1+(m.data//field-1)//16
        assert (field>0).all() and (codes<=31).all()
        w=m.indices
        phrase=vocab[w]>=VOC
        val=idf[w]*np.sqrt(pop[codes])*(1+.25*phrase)
        rid=np.repeat(np.arange(m.shape[0]),counts[-1])
        order=np.lexsort((-val,rid))
        slot=np.arange(len(order))-m.indptr[rid]
        keep=slot<WIDTH
        take=order[keep]
        dest=(startrow+rid[keep],slot[keep])
        score[dest]=np.stack([np.rint(idf[w[take]]*22),codes[take],field[take],phrase[take]],1)
        term[dest]=1+w[take]
        if startrow%600000==0:print('paired',startrow,round(time.perf_counter()-start,2),flush=True)
    ptr=np.r_[0,np.cumsum(np.concatenate(counts))]
    ids=np.concatenate(posts)
    assert np.array_equal((term>0).sum(1),np.minimum(np.diff(ptr),WIDTH))
    seconds=time.perf_counter()-start
    save(EDGES,inputs=inputs(),keys=keys,ptr=ptr,ids=ids,score=score,term=term,
         seconds=seconds,commit=commit())
    print('witnesses',len(keys),len(ids),'seconds',round(seconds,1),flush=True)

if __name__=='__main__':
    with threadpool_limits(2):build()

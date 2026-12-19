"""A word can match because it describes the bought product or because
reviewers of other products say it. Estimate that second probability on
donor reviews whose complete listing lacks the word. The null permutes
the fitted rates among tokens of the same catalog frequency band."""
import time
import numpy as np
from outside_voice import D,design,sha,save,commit
from graph_inputs import unpack,matrix,origin
from duel_relay_words import EDGES,inputs,index,VOC,threadpool_limits
from scipy.sparse import csr_matrix

LAW=D/'law.npz'
def lineage():return [sha(EDGES),*origin()]
def perm(x,df,parts):
    # Equal occurrence counts agree exactly for the rarest terms.
    bins=np.minimum(df,32+np.floor(np.log2(np.maximum(1.,df/32))*8).astype(int))
    rng=np.random.default_rng(304856)
    out=x.copy()
    for group in np.unique(parts):
        for tag in np.unique(bins[parts==group]):
            idx=np.flatnonzero((parts==group)&(bins==tag))
            out[idx]=x[rng.permutation(idx)]
    return out
def rate(query,catalog,g,src):
    # Each variable counts unique (review,term) pairs. A product without
    # a term offers five independent exposure opportunities for that term.
    d=catalog[g[src]].astype(bool).astype('i')
    count=np.asarray(d.sum(0)).ravel()
    y=sum(query[j::5] for j in range(5)).astype('i')
    denom=5*(len(src)-count)
    other=np.asarray(y.sum(0)-y.multiply(d).sum(0)).ravel()
    assert (0<=other).all() and (other<=denom).all()
    return (other/denom.clip(min=1)).astype('f')

def packed(name,terms,rows=None):
    u,t=index(name,rows)
    j=np.searchsorted(terms,t).clip(max=len(terms)-1)
    ok=terms[j]==t
    if rows is not None:
        owner=np.searchsorted(rows,u[ok]//5)*5+u[ok]%5
        size=len(rows)*5
    else:owner=u[ok];size=50000
    result=csr_matrix((np.ones(len(owner),'i'),(owner,j[ok])),shape=(size,len(terms)))
    result.data.fill(1)
    return result

def run():
    if LAW.exists():
        assert np.load(LAW)['proof'].tolist()==lineage()
        return
    start=time.perf_counter()
    g,f,tr,b,h=design()
    src=np.flatnonzero(f==0)
    a=np.load(EDGES)
    assert a['inputs'].tolist()==inputs()
    assert not np.isin(a['keys']%50000,g[src]).any()
    # Reuse only the vocabulary lookup convention of EDGES. Translation from
    # the stored integer to a word or phrase has no fitted frequency.
    terms=np.unique(index('review',tr)[1])
    assert len(terms)==int(a['ids'].max()) or len(terms)>=int(a['term'].max())
    q=packed('review',terms,src)
    doc=sum(packed(n,terms) for n in ('title','features','description','store')).tocsr()
    df=np.bincount(doc.indices,minlength=len(terms))
    observed=rate(q,doc,g,src)
    fake=perm(observed,df,terms>=VOC)
    idf=np.log(50001./(df+1)).astype('f')
    weight=np.stack([idf,*[-np.log(np.exp(-idf)+(1-np.exp(-idf))*r) for r in [fake,observed]]])
    assert np.all(weight>=-1.e-6) and (weight<=idf+1.e-5).all()
    law=np.pad(np.rint(weight*22).astype('u1'),((0,0),(1,0)))
    term=a['term']
    assert np.array_equal(law[0,term],a['score'][:,:,0])
    changed=((law[2,term]!=law[0,term])&(term!=0)).any(1)
    fields=[]
    r=matrix(*unpack('review'))[np.ravel(src[:,None]*5+np.arange(5))].astype('i')
    title=matrix(*unpack('title'))
    details=sum(matrix(*unpack(n)) for n in ('features','description','store')).tocsr()
    all_docs=(title+details).tocsr()
    bg=rate(r,all_docs,g,src)
    for channel in (title,details):
        freq=np.bincount(channel.indices,minlength=VOC)
        base=np.log(50001./(freq+1)).astype('f')
        pair=[perm(bg,freq,np.zeros(VOC,'i')),bg]
        fields.append(np.stack([base,*[-np.log(np.exp(-base)+(1.-np.exp(-base))*t) for t in pair]]))
    save(LAW,proof=lineage(),law=law,fields=fields,seconds=time.perf_counter()-start,commit=commit())
    print('reconstructed duel, changed tuples',len(term),int(changed.sum()),'secs',round(time.perf_counter()-start,2))
if __name__=='__main__':
    with threadpool_limits(2):run()

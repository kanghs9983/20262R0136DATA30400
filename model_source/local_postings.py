"""Task-only, label-independent postings. No pretrained models, old candidates or tokenizers."""
from pathlib import Path
import re,time
import numpy as np
from scipy import sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupShuffleSplit
from main import records,words

OUT=Path("outputs/v257_local_index")
N=15199
DEV=800
TOKEN=re.compile(r"[a-z]+[0-9]+[a-z0-9]*|[a-z]{2,}|\d+(?:\.\d+)?[a-z]*")
def tokens(x):
    for t in TOKEN.findall(x.casefold()):
        if len(t)>4 and t.endswith("s") and not t.endswith(("ss","us","is")):
            t=t[:-1]
        yield t

def groups():
    rows=records(Path('data/train_gold.json'))
    docs=records(Path('data/catalog.json'))
    ix={x['item_id']:i for i,x in enumerate(docs)}
    assert len(ix)==len(docs)==50000
    item=[x['item_id'] for x in rows]
    g=np.array([ix[x] for x in item],np.int32)
    assert len(np.unique(g))==len(rows)==20000
    fit,h=next(GroupShuffleSplit(1,test_size=.2,random_state=42).split(rows,groups=item))
    a,b=next(GroupShuffleSplit(1,test_size=.05,random_state=304102).split(fit,groups=g[fit]))
    rng=np.random.default_rng(304102)
    # Keep the v203 exclusion of a near-duplicate at fit position 2979, not an item feature.
    tr=np.delete(fit[rng.permutation(a)],2979)
    idx=np.r_[tr,fit[rng.permutation(b)],h]
    assert len(tr)==N and len(b)==DEV and len(h)==4000
    return docs,[rows[i] for i in idx],g[idx]

def count(t,seq):
    m=t.transform(seq).tocsr()
    m.sort_indices()
    return m

def features():
    start=time.perf_counter()
    docs,rows,g=groups()
    fields=[[words(x[k]) for x in docs] for k in ('title','store','features','description')]
    # Fit vocabulary on catalog only, retain singleton identifiers. Boundary words never join fields.
    t=CountVectorizer(tokenizer=lambda x:list(tokens(x)),token_pattern=None,lowercase=False,
                      ngram_range=(1,2),dtype=np.float32)
    t.fit(s for field in fields for s in field)
    title,store,body,desc=(count(t,f) for f in fields)
    body+=desc
    rev=count(t,(r['text'] for x in rows for r in x['reviews']))
    rev.data.fill(1)
    a=sp.csr_matrix((np.ones(rev.shape[0],np.float32),np.arange(rev.shape[0]),
                    np.arange(0,rev.shape[0]+1,5)),shape=(len(rows),rev.shape[0]))
    q=a@rev
    df=(title+store+body).getnnz(axis=0)
    # No validation-dependent pruning. Frozen catalog dictionary also defines the test path.
    keep=(df<=.20*len(docs)) & (df>0)
    df=df[keep]
    meta=np.zeros((len(df),3),np.float32)
    ids=np.cumsum(keep)-1
    for token,j in t.vocabulary_.items():
        if keep[j]:
            meta[ids[j]]=(' ' in token,any(v.isdigit() for v in token),min(len(token),20)/20)
    for key,x in [('q',q),('rev',rev),('title',title),('store',store),('body',body)]:
        x=x[:,keep].tocsr()
        x.sort_indices()
        sp.save_npz(OUT/(key+'.npz'),x,compressed=False)
    np.savez(OUT/'layout.npz',gold=g,qids=np.array([r['query_id'] for r in rows]),df=df,
             meta=meta,seconds=time.perf_counter()-start)
    print('indexed',len(rows),len(docs),len(df),round(time.perf_counter()-start,2),flush=True)

def matrix(name):
    return sp.load_npz(OUT/(name+'.npz'))

def field(name):
    m=matrix(name)
    length=m.sum(1).A1
    norm=.55+.45*length/max(length.mean(),1)
    m.data[:]=2*m.data/(m.data+np.repeat(norm,np.diff(m.indptr)))
    return m

def index():
    OUT.mkdir(exist_ok=True)
    if not (OUT/'layout.npz').exists():
        features()
    if (OUT/'mined.npz').exists():return
    start=time.perf_counter()
    z=np.load(OUT/'layout.npz')
    q=matrix('q')
    idf=np.log(50001/(z['df']+.5)).astype('f')
    q.data[:]=np.sqrt(q.data)*idf[q.indices]*(1-.60*z['meta'][q.indices,0])
    d=(field('title')+.65*field('store')+.45*field('body')).T.tocsr()
    order=[]
    for i in range(0,q.shape[0],96):
        s=(q[i:i+96]@d).toarray()
        # Stable fallback only in true ties. No gold insertion.
        k=300
        ind=np.argpartition(-s,k-1,axis=1)[:,:k]
        v=np.take_along_axis(s,ind,1)
        order.append(np.take_along_axis(ind,np.lexsort((ind,-v),axis=1),1).astype('i'))
    np.savez(OUT/'mined.npz',rank=np.vstack(order),seconds=time.perf_counter()-start)
    print('mined',round(time.perf_counter()-start,2),flush=True)

if __name__=='__main__':
    index()

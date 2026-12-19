"""Find catalog substitutions by paired left and right contexts, never labels.
Keep the semantics of each field boundary. Only store local numeric postings.
"""
import time
from pathlib import Path
import numpy as np
from scope_data import unpack,save,REV,verified,verify,D,sha
from scope_trial import matrix
from threadpoolctl import threadpool_limits

ROOT=Path('outputs/template_isolation')
ROOT.mkdir(exist_ok=True)
FILE=ROOT/'inventory.npz'
FIELDS=('title','features','description')
V=30522

def frames(ptr,w):
    assert max(w)<32768
    # Four 15-bit pieces plus one title indicator are a collision-free key.
    length=np.diff(ptr)
    pos=np.arange(len(w)-4,dtype='i')
    owner=np.repeat(np.arange(len(length),dtype='i'),length)
    pos=pos[owner[pos]==owner[pos+4]]
    a=w[pos].astype('i8')
    for j in [1,3,4]:a=(a<<15)|w[pos+j]
    return a,w[pos+2],owner[pos]

def build():
    if FILE.exists():return
    t=time.perf_counter()
    verified()
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(verify()/'tokenizer.json'))
    ok=np.array([any(c.isalnum() for c in tok.id_to_token(j)) for j in range(V)])
    doc=sum(matrix(*unpack(field)) for field in FIELDS+('store',)).tocsr()
    doc.data.fill(1)
    df=doc.getnnz(axis=0)
    # Suppress ubiquitous tokens and one-off strings with no catalog recurrence.
    ok&=(df>=2)&(df<7500)
    blocks=[]
    for field in FIELDS:
        c,u,p=frames(*unpack(field))
        if field=='title':c|=1<<60
        use=ok[u]
        blocks.append((c[use],u[use],p[use]))
    c,u,p=(np.concatenate(v) for v in zip(*blocks))
    del blocks
    order=c.argsort(kind='stable')
    c,u,p=c[order],u[order],p[order]
    del order
    first=np.r_[0,np.flatnonzero(np.diff(c))+1]
    # At least two values owned by at least two listings.
    def diverse(v):return np.minimum.reduceat(v,first)!=np.maximum.reduceat(v,first)
    keep=diverse(p)&diverse(u)
    count=np.diff(np.r_[first,len(c)])
    # A large open-ended slot does not identify an alternative value.
    keep&=count<=32
    use=np.repeat(keep,count)
    group=np.repeat(np.arange(int(keep.sum()),dtype='i'),count[keep])
    title=c[first[keep]]>=(1<<60)
    p,u=p[use],u[use]
    # Coalesce only identical document, context and value triples.
    ix=np.lexsort((p,u,group))
    p,u,group=[a[ix] for a in (p,u,group)]
    distinct=np.r_[True,(np.diff(group)!=0)|(np.diff(p)!=0)|(np.diff(u)!=0)]
    p,u,group=[a[distinct] for a in (p,u,group)]
    edges=[]
    ptr=np.r_[0,np.flatnonzero(np.diff(group))+1,len(group)]
    # Exclude a candidate's own listing and values it describes elsewhere.
    for n in np.unique(np.diff(ptr)):
        start=ptr[:-1][np.diff(ptr)==n]
        for offset in range(0,len(start),5000):
            rows=start[offset:offset+5000,None]+np.arange(n)
            a,b,d=np.where((p[rows][:,:,None]!=p[rows][:,None,:])&
                           (u[rows][:,:,None]!=u[rows][:,None,:]))
            left,right=rows[a,b],rows[a,d]
            edges.append(np.stack([left,u[right]],1).astype('i'))
    edge=np.unique(np.concatenate(edges),axis=0)
    src,other=edge.T
    absent=np.asarray(doc[p[src],other]).ravel()==0
    src,other=src[absent],other[absent]
    assert len(src)>0 and not (u[src]==other).any()
    save(FILE,doc=p,term=u,frame=group,context=c[first[keep]],title=title,source=src,other=other,df=df,
         seconds=time.perf_counter()-t,rev=REV,inputs=[sha(D/(field+'.npz')) for field in FIELDS+('store',)])
    print('frames / products / edges / title edges / sec',len(title),np.unique(p[src]).size,
          len(src),int(title[group[src]].sum()),round(time.perf_counter()-t,1))
if __name__=='__main__':
    with threadpool_limits(2):build()

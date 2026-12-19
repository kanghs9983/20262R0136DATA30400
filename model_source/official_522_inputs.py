"""Frozen v522 test features. No fit on test text, no network, no new labels."""
import os
os.environ.setdefault('RAYON_NUM_THREADS','2')
import time
import numpy as np
from scipy import sparse as sp
from threadpoolctl import threadpool_limits
from official_local_index import inputs,DIR
from local_postings import OUT as L,N,groups,matrix
OUT=L.parent/'v522_official'
OUT.mkdir(exist_ok=True)
C=L.parent/'v428_encoder'
B=L.parent/'v444_base'

def save(path,**kw):
    tmp=path.with_suffix('.partial.npz')
    np.savez(tmp,**kw)
    os.replace(tmp,path)

def pad(rev):
    a=np.load(L/'layout.npz')
    use=a['meta'][:,0]==0
    idf=np.log(50001./(a['df'][use]+.5)).astype('f')
    m=rev[:,use].tocsr()
    x=np.zeros((m.shape[0],40),'i')
    for i in range(len(x)):
        lo,hi=m.indptr[i:i+2]
        j=m.indices[lo:hi]
        if len(j)>40:j=j[np.argsort(-idf[j]*np.sqrt(m.data[lo:hi]),kind='stable')[:40]]
        x[i,:len(j)]=j+1
    return x.reshape(-1,5,40)

def pieces(seq):
    from pinned_bert import verify
    from tokenizers import Tokenizer,BertWordPieceTokenizer
    tok=Tokenizer.from_file(str(C/'tokenizer.json'))
    word=BertWordPieceTokenizer(str(verify()/'vocab.txt'),lowercase=True)
    a=np.zeros((len(seq),96),'i')
    b=np.zeros_like(a)
    for i in range(0,len(seq),256):
        chunk=seq[i:i+256]
        for j,t in enumerate(tok.encode_batch([' '.join(s.split()) for s in chunk])):
            v=t.ids
            if len(v)>96:v=v[:71]+[3]+v[-24:]
            a[i+j,:len(v)]=v
        for j,t in enumerate(word.encode_batch(chunk)):
            v=t.ids
            if len(v)>96:v=v[:95]+[102]
            b[i+j,:len(v)]=v
    return a,b

def phrase(docs,fit,rows):
    from phrase_layout import PAT,normalize,tokenize,WIDTH,Counter,CountVectorizer,words
    c=CountVectorizer(analyzer=tokenize,binary=True,dtype=np.int32)
    c.fit(' '.join(words(d[k]) for k in ['title','store','features','description']) for d in docs)
    freq=Counter(normalize(i) for q in fit[:N] for review in q['reviews'] for i in PAT.findall(review['text']))
    vocab={w:j+2 for j,(w,n) in enumerate(freq.most_common(8190)) if n>=15}
    shape=(len(rows),5,WIDTH)
    ids=np.zeros(shape,'i');lang=np.zeros(shape,'i');x=np.zeros((*shape,6),'f')
    for i,q in enumerate(rows):
        for j,r in enumerate(q['reviews']):
            text=PAT.findall(r['text'])
            raw=enumerate(text) if len(text)<=WIDTH else [*enumerate(text[:47]),*enumerate(text[-16:],48)]
            for a,tok in raw:
                h=normalize(tok)
                ids[i,j,a]=c.vocabulary_.get(h,-1)+1
                lang[i,j,a]=vocab.get(h,1)
                x[i,j,a]=(len(tok)/12,tok.isupper(),tok.istitle(),any(k.isdigit() for k in tok),
                          tok[0].isalnum(),a/WIDTH)
    return dict(ids=ids,lang=lang,x=x)

def prepare():
    rows,ids=inputs()
    t=time.perf_counter()
    if not (OUT/'alignment.npz').exists():
        assert np.array_equal(pad(matrix('rev')[:500]),np.load(L.parent/'v408_align/inputs.npz')['q'][:100])
        q=pad(sp.load_npz(DIR/'reviews.npz'))
        assert q.shape==(len(ids),5,40)
        save(OUT/'alignment.npz',qids=ids,q=q)
        print('alignment',len(q),flush=True)
    if all((OUT/k).exists() for k in ['pieces.npz','phrase.npz']):return
    docs,fit,_=groups()
    sample=64
    both=fit[:sample]+rows
    if not (OUT/'pieces.npz').exists():
        a,b=pieces([s['text'] for r in both for s in r['reviews']])
        m=5*sample
        assert np.array_equal(a[:m],np.load(C/'pieces.npz')['review'].reshape(-1,96)[:m])
        assert np.array_equal(b[:m],np.load(B/'pieces.npz')['review'][:m])
        save(OUT/'pieces.npz',qids=ids,corpus=a[m:],bert=b[m:])
        print('pieces',len(a)-m,round(time.perf_counter()-t),flush=True)
    if not (OUT/'phrase.npz').exists():
        f=phrase(docs,fit,both)
        prev=np.load(L.parent/'v411_phrase/layout.npz')
        assert all(np.array_equal(v[:sample],prev[k][:sample]) for k,v in f.items())
        save(OUT/'phrase.npz',qids=ids,**{k:v[sample:] for k,v in f.items()})
        print('phrase',len(ids),round(time.perf_counter()-t),flush=True)

def partial():
    """Apply the frozen training-only within-leaf ridge transform to test reviews."""
    if all((OUT/f'coef{k}.npz').exists() for k in range(4)):return
    from conditional_kernels import streams,OUT as partial_dir
    from sklearn.preprocessing import normalize
    g,leaf,fold,route,q,d=streams()
    ids=np.load(DIR/'memory.npz')['qids']
    f=matrix('q')[:N].getnnz(0)
    ix=(f>=2)&(f<.12*N)
    h=sp.load_npz(DIR/'counts.npz')[:,ix].tocsr()
    w=np.log((N+.5)/(f[ix]+.5))**.72*(1-.5*np.load(L/'layout.npz')['meta'][ix,0])
    h.data=(np.log1p(h.data)*w[h.indices]).astype('f')
    tests=sp.vstack([q[N:N+32],normalize(h)],format='csr')
    for k in range(4):
        file=OUT/f'coef{k}.npz'
        if file.exists():continue
        ref=np.load(partial_dir/f'block{k}.npz')
        rows=np.flatnonzero(fold!=k)
        rows=rows[np.argsort(leaf[rows],kind='stable')]
        assert np.array_equal(np.flatnonzero(route==k),ref['docs'])
        r=q[rows];b=d[g[rows]]
        qr=(tests@r.T).toarray()
        lines=np.r_[0,1+np.flatnonzero(np.diff(leaf[rows])),len(rows)]
        for l,u in zip(lines[:-1],lines[1:]):
            sl=slice(l,u);n=u-l
            if n==1:
                qr[:,sl]=0
                continue
            rr,bb=r[sl],b[sl]
            gram=(rr@rr.T+bb@bb.T).toarray()
            center=np.eye(n)-1./n
            inv=center@np.linalg.solve(center@gram@center+.55*np.eye(n),center)
            qr[:,sl]=qr[:,sl]@inv.astype('f')
        qr/=np.maximum(np.linalg.norm(qr,axis=1,keepdims=True),.01)
        a=qr.astype('e')
        np.testing.assert_allclose(a[:32],ref['coef'][:32],atol=5e-4)
        save(file,qids=ids,x=a[32:])
        del qr,a
        print('kernel',k,len(ids),flush=True)
if __name__=='__main__':
    with threadpool_limits(2):
        prepare()
        partial()

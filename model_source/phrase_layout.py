"""Sequence inputs for context-aware, exact catalog mentions.
Surface forms stay local. Vocabularies use catalog and fitting text only.
"""
from local_postings import groups,N,DEV,OUT as LOCAL
from main import words
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np,time,re
OUT=LOCAL.parent/'v411_phrase'
OUT.mkdir(exist_ok=True)
PAT=re.compile(r"[a-zA-Z0-9]+(?:[.][0-9]+)?|[!?.,;:()-]")
WIDTH=64
def normalize(s):
    s=s.lower()
    if len(s)>4 and s.endswith("s") and not s.endswith(("is","us","ss")):s=s[:-1]
    return s
def tokenize(s):
    return (normalize(i) for i in PAT.findall(s) if i[0].isalnum())
def build():
    path=OUT/'layout.npz'
    if path.exists():return
    t=time.perf_counter()
    docs,rows,g=groups()
    assert np.array_equal(np.load(LOCAL/'layout.npz')['gold'],g)
    c=CountVectorizer(analyzer=tokenize,binary=True,dtype=np.int32)
    def field(keys):
        return (' '.join(words(d[key]) for key in keys) for d in docs)
    c.fit(field(['title','store','features','description']))
    title=c.transform(field(['title']));store=c.transform(field(['store']))
    body=c.transform(field(['features','description']))
    bit=(title+2*store+4*body).tocsr()
    bit.sort_indices()
    assert bit.data.min()>0 and bit.data.max()<=7
    df=bit.getnnz(0)
    freq=Counter(normalize(i) for q in rows[:N] for review in q['reviews'] for i in PAT.findall(review['text']))
    dictionary={w:j+2 for j,(w,n) in enumerate(freq.most_common(8190)) if n>=15}
    print('catalog terms, learned context vocabulary',len(df),len(dictionary),flush=True)
    shape=(len(rows),5,WIDTH)
    ids=np.zeros(shape,'i');lang=np.zeros(shape,'i');x=np.zeros((*shape,6),'f')
    for i,q in enumerate(rows):
        for j,r in enumerate(q['reviews']):
            text=PAT.findall(r['text'])
            # Keep both ends but enforce a gap across a truncated review.
            raw=enumerate(text) if len(text)<=WIDTH else [*enumerate(text[:47]),*enumerate(text[-16:],48)]
            for a,tok in raw:
                h=normalize(tok)
                word=c.vocabulary_.get(h,-1)
                ids[i,j,a]=word+1
                lang[i,j,a]=dictionary.get(h,1)
                x[i,j,a]=(len(tok)/12,tok.isupper(),tok.istitle(),any(k.isdigit() for k in tok),
                          tok[0].isalnum(),a/WIDTH)
    # 32-bit keys for exact token lookup and 3 field bits in the low bits.
    m=bit.indices.max()+1
    assert m*8<2**30
    width=int(np.diff(bit.indptr).max()+1)
    values=np.full((len(docs),width),2**30,'i')
    for i in range(len(docs)):
        l,r=bit.indptr[i:i+2]
        values[i,:r-l]=(bit.indices[l:r]+1)*8+bit.data[l:r]
    idf=np.r_[0,np.log(50001/(df+.5))].astype('f')
    idf[idf<1.35]=0.
    np.savez(path,ids=ids,lang=lang,x=x,idf=idf,docs=values,seconds=time.perf_counter()-t)
    print('indexed',width,round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':build()

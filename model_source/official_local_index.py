"""Recreate the frozen v257 dictionary and encode official inputs for v278.
This module never fits on query data or changes a historical cache.
"""
from pathlib import Path
import time
import numpy as np
from scipy import sparse as sp
from sklearn.feature_extraction.text import CountVectorizer
from main import records,words
from local_postings import OUT,tokens,count,field,matrix

DIR=OUT.parent/'v278_checked_official'
ARCH=OUT.parent/'v240_cold_capacity/official'
DATA=Path('data')

def inputs():
    DIR.mkdir(exist_ok=True)
    tests=records(DATA/'test_queries.json')
    ids=np.array([q['query_id'] for q in tests])
    assert len(set(ids))==len(ids)==19858 and all(len(q['reviews'])==5 for q in tests)
    assert np.array_equal(ids,np.load(ARCH/'case.npz')['qids'])
    return tests,ids

def tokenize():
    start=time.perf_counter()
    tests,ids=inputs()
    path=DIR/'reviews.npz'
    if not path.exists():
        docs=records(DATA/'catalog.json')
        v=CountVectorizer(tokenizer=lambda x:list(tokens(x)),token_pattern=None,lowercase=False,
                          ngram_range=(1,2),dtype=np.float32)
        m=v.fit_transform(words(d[f]) for f in ['title','store','features','description'] for d in docs)
        n=len(docs)
        assert n==50000
        df=(m[:n]+m[n:2*n]+m[2*n:3*n]+m[3*n:]).getnnz(axis=0)
        keep=(df<=n*.20)&(df>0)
        assert np.array_equal(df[keep],np.load(OUT/'layout.npz')['df'])
        assert (m[:n,keep]!=matrix('title')).nnz==0
        del m
        r=count(v,(x['text'] for row in tests for x in row['reviews']))[:,keep].tocsr()
        r.data.fill(1)
        r.sort_indices()
        sp.save_npz(path,r,compressed=False)
        print('dictionary verified',r.shape,round(time.perf_counter()-start,1),flush=True)
    else:r=sp.load_npz(path)
    q=sum(r[j::5] for j in range(5)).tocsr()
    q.sort_indices()
    sp.save_npz(DIR/'counts.npz',q,compressed=False)
    stats=np.load(OUT/'layout.npz')
    q.data=np.sqrt(q.data)*np.log(50001/(stats['df']+.5)).astype('f')[q.indices]*(1-.6*stats['meta'][q.indices,0])
    d=(field('title')+.65*field('store')+.45*field('body')).T.tocsr()
    result=[]
    for i in range(0,q.shape[0],96):
        x=(q[i:i+96]@d).toarray()
        a=np.argpartition(-x,299,axis=1)[:,:300]
        z=np.take_along_axis(x,a,axis=1)
        result.append(np.take_along_axis(a,np.lexsort((a,-z),axis=1),1).astype('i'))
    np.savez(DIR/'lexical.npz',qids=ids,pool=np.vstack(result))
    print('lexical',len(ids),round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    if not (DIR/'lexical.npz').exists():tokenize()

"""Full-review exact evidence conditional on the frozen SPLADE top 40."""
import time
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from splade_full_mining import OUT,split
from splade_origin_features import pools,DEPTH
from sparse_memory_encode import load_tokens
from memory_views import words


def phrases(tokens,special):
    a=tokens.astype(np.int64)
    ok=~np.isin(tokens,special)
    return np.where(ok[:,:-1]&ok[:,1:],32768*a[:,:-1]+a[:,1:],-1)


def prepare(review,field,special,bigram,width):
    if bigram:
        codes=phrases(field,special)
        keys,encoded=np.unique(codes,return_inverse=True)
        assert keys[0]==-1
        width=len(keys)
        docs=words(encoded.reshape(codes.shape),width).sign()
        def convert(tokens):
            pairs=phrases(tokens,special)
            col=np.searchsorted(keys,pairs).clip(max=width-1)
            col[keys[col]!=pairs]=0
            return words(col,width).sign()
    else:
        docs=words(field,width).sign()
        def convert(tokens):
            return words(tokens,width).sign()
    w=np.log1p(len(field)/(1+np.bincount(docs.indices,minlength=width))).astype(np.float32)
    w[w<1.8]=0
    w[0 if bigram else special]=0
    query=[convert(review[:,j]) for j in range(5)]
    return docs,w,query


def score(docs,w,query,rows,items):
    covered=sum(query)
    doc_mass=docs@w
    out=[]
    for first in range(0,len(rows),128):
        group=rows[first:first+128]
        ids=items[first:first+128]
        flat=ids.ravel()
        index=np.repeat(group,ids.shape[1])
        d=docs[flat]
        overlap=d.multiply(covered[index]).tocsr()
        terms=w[overlap.indices]
        count=overlap.data.copy()
        def mass(values):
            overlap.data=values.astype(np.float32)
            return np.asarray(overlap.sum(1)).ravel()
        amount=mass(terms)
        recurrence=mass(terms*(count>=2))
        specificity=mass(terms**2*count)
        strongest=overlap.max(axis=1).toarray().ravel()
        blocks=[amount,amount/doc_mass[flat].clip(min=1),recurrence,specificity,strongest]
        per_review=[]
        for q in query:
            m=d.multiply(q[index]).tocsr()
            m.data=w[m.indices]
            per_review.append(np.asarray(m.sum(1)).ravel())
        v=np.stack(per_review,axis=1).reshape(len(group),ids.shape[1],5)
        # Judge evidence relative to the natural shortlist only, even when tail products are appended.
        ref=v[:,:DEPTH]
        peak=ref.max(1,keepdims=True)
        rel=v/(peak+1.)
        distinct=(v-ref.mean(1,keepdims=True))/(1.+ref.std(1,keepdims=True))
        out.append(np.dstack([np.column_stack(blocks).reshape(*ids.shape,-1),
                              (v>0).sum(2),rel.mean(2),rel.max(2),np.sort(rel,axis=2)[:,:,3],
                              distinct.mean(2),distinct.max(2)]).astype(np.float32))
    return np.concatenate(out)


def run():
    ids,review,doc,idf,special=load_tokens()
    assert np.array_equal(split()[0],ids)
    from pathlib import Path
    with np.load(Path("outputs/v102_long_cross/training_tokens.npz")) as t, \
         np.load(Path("outputs/v128_transfer/local_mapping.npz")) as m:
        title=t["title"][m["catalog_permutation"]]
    sets=list(pools())
    result={n:[] for n,_,_ in sets}
    start=time.perf_counter()
    for kind,field in (("title",title),("document",doc)):
        for gram in (False,True):
            args=prepare(review,field,special,gram,len(idf))
            for n,rows,items in sets:
                result[n].append(score(*args,rows,items))
            print(kind,1+gram,round(time.perf_counter()-start,1),flush=True)
    for n,blocks in result.items():
        x=np.concatenate(blocks,2)
        assert np.isfinite(x).all()
        np.save(OUT/(n+"_phrase.npy"),x)


if __name__=="__main__":
    with threadpool_limits(1):
        run()

"""v214+ reusable review representations. Never include a query review in its own memory."""
import hashlib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize
from sparse_memory_encode import OUT, load_tokens
from challenger_nomination import words

SLOTS = {"main":([3,4],[0,1,2]),"alternate":([0,4],[1,2,3])}


def lexical():
    ids,reviews,docs,idf,special = load_tokens()
    raw = reviews.reshape(-1,reviews.shape[-1])
    # Block identical cached reviews, including accidental cross-product duplicates.
    hashes = np.array([hashlib.sha256(row.tobytes()).digest() for row in raw],dtype="S32")
    _,idx,counts = np.unique(hashes,return_inverse=True,return_counts=True)
    unique = (counts[idx]==1) & (raw!=special[0]).any(1)
    x = words(raw,len(idf))
    transformer = TfidfTransformer(sublinear_tf=True).fit(x[:80000])
    transformer.idf_ = np.where(transformer.idf_ < 2.,0.,transformer.idf_).astype(np.float32)
    transformer.idf_[special] = 0.
    matrix = transformer.transform(x)
    sparse.save_npz(OUT/"tfidf.npz",matrix)
    np.savez_compressed(OUT/"layout.npz",ids=ids,unique=unique.reshape(-1,5),width=len(idf))
    print("duplicate/empty excluded",int((~unique).sum()),flush=True)


def encoding(name,kind="reviews"):
    if name=="tfidf":
        return sparse.load_npz(OUT/"tfidf.npz")
    n = 100000 if kind=="reviews" else 50000
    blocks = []
    with np.load(OUT/"layout.npz") as layout:
        width = int(layout["width"])
    for i in range(0,n,5000):
        with np.load(OUT/f"{name}_{kind}_{i:06}.npz") as z:
            v = z["value"].astype(np.float32)
            if name=="splade":
                block = sparse.csr_matrix((v.ravel(),z["index"].ravel(),np.arange(0,v.size+1,v.shape[1])),
                                          shape=(len(v),width))
                block.eliminate_zeros()
                block.sort_indices()
            else:
                block = v
            blocks.append(block)
    return sparse.vstack(blocks,format="csr") if name=="splade" else np.vstack(blocks)


def combine(x, rows, slots, valid=None):
    idx = rows[:,None]*5+np.asarray(slots)
    active = np.ones(idx.shape,np.float32) if valid is None else valid[rows][:,slots].astype(np.float32)
    mix = sparse.csr_matrix((active.ravel(),idx.ravel(),np.arange(0,idx.size+1,len(slots))),
                            shape=(len(rows),x.shape[0]))
    return normalize(mix@x)


def search(query, docs, ids, size):
    bank = docs.T
    if sparse.issparse(bank):
        bank = bank.tocsr()
    else:
        bank = np.ascontiguousarray(bank)
    items,values = [],[]
    for start in range(0,query.shape[0],128):
        scores = query[start:start+128] @ bank
        if sparse.issparse(scores):
            scores = scores.toarray()
        top = np.argpartition(-scores,size,axis=1)[:,:size]
        merit = np.take_along_axis(scores,top,1)
        order = np.argsort(-merit,axis=1,kind="stable")
        items.append(ids[np.take_along_axis(top,order,1)])
        values.append(np.take_along_axis(merit,order,1))
    return np.vstack(items),np.vstack(values)


if __name__=="__main__":
    lexical()

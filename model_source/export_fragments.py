"""Official local v307 queries. Recover the v281 column mask from catalog only."""
import time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer,HashingVectorizer
from official_local_index import DATA,DIR,ARCH,inputs,records,words
from fragment_search import ROOT as FRAG,normalize

OUT=DIR.parent/'v307_transport_official'
def build():
    OUT.mkdir(exist_ok=True)
    t=time.perf_counter()
    target=OUT/'fragments.npz'
    if target.exists():return
    if not (OUT/'chars.npz').exists():
        docs=records(DATA/'catalog.json')
        rows,ids=inputs()
        def seq():
            for fields in [('title','store'),('features','description')]:
                for d in docs:yield ' '.join(words(d[f]) for f in fields)
            for row in rows:
                for r in row['reviews']:yield r['text']
        vect=CountVectorizer(preprocessor=normalize,token_pattern=r'(?u)\b[a-z0-9]{2,}\b',
                             dtype=np.float32,binary=True)
        x=vect.fit_transform(seq()).tocsr()
        frag=HashingVectorizer(analyzer='char',ngram_range=(4,5),alternate_sign=False,binary=True,
            n_features=2**22,dtype=np.float32,norm='l1',lowercase=False)
        enc=frag.transform('^'+s+'$' for s in vect.get_feature_names_out())
        def convert(y):
            a=(y@enc).tocsr()
            a.data=np.minimum(1.,a.data)
            a.sort_indices()
            return a
        head=convert(x[:50000])
        body=convert(x[50000:100000])
        df=(head+body).getnnz(0)
        keep=(df>0)&(df<2500)
        assert np.array_equal(df[keep],np.load(FRAG/'ready.npz')['df'])
        for name,a in [('title',head),('body',body)]:
            diff=a[:,keep]-sp.load_npz(FRAG/(name+'.npz'))
            assert diff.nnz==0 or np.abs(diff.data).max()<1.e-5
        del head,body,rows,docs
        rv=convert(x[100000:])[:,keep]
        q=sum(rv[j::5] for j in range(5)).tocsr()
        q.sort_indices()
        sp.save_npz(OUT/'chars.npz',q,compressed=False)
        del x,enc,rv
        print('index verified',len(ids),round(time.perf_counter()-t),flush=True)
    else:
        q=sp.load_npz(OUT/'chars.npz')
        ids=np.load(ARCH/'case.npz')['qids']
    w=np.load(FRAG/'fold4.npz')
    inv=0
    for name,scale in [('title',1.),('body',.5)]:
        a=sp.load_npz(FRAG/(name+'.npz'))
        norm=np.maximum(.2,a.sum(1).A1/np.maximum(1.,a.sum(1).mean()))
        a.data=w[name][a.indices]*np.sqrt(a.data)*scale/np.repeat(.7+.3*norm,np.diff(a.indptr))
        inv=inv+a
    inv=inv.T.tocsr()
    ranks=[];scores=[];full=[]
    for i in range(0,len(ids),96):
        a=q[i:i+96]
        a.data=np.sqrt(a.data)
        s=(a@inv).toarray()
        m=np.argpartition(-s,299,axis=1)[:,:300]
        val=np.take_along_axis(s,m,1)
        order=np.lexsort((m,-val),axis=1)
        ranks.append(np.take_along_axis(m,order,1).astype('i'))
        scores.append(np.take_along_axis(val,order,1))
        if i%4800==0:print('scored',i,round(time.perf_counter()-t),flush=True)
    np.savez(target,qids=ids,rank=np.vstack(ranks),score=np.vstack(scores),seconds=time.perf_counter()-t)
    print('ready',len(ids),round(time.perf_counter()-t),flush=True)

if __name__=='__main__':build()

"""v281. Learn field-specific evidence for character fragments on positive products.
No legacy input. Cache a training-independent subword index and cross-fit its weights.
"""
import time,re
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from sklearn.feature_extraction.text import CountVectorizer,HashingVectorizer
from main import words
from local_postings import groups,OUT,N,DEV

ROOT=OUT.parent/'v281_fragment'
def normalize(s):
    return re.sub(r"(?<=[a-z0-9])[-./](?=[a-z0-9])","",s.lower())

def build():
    ROOT.mkdir(exist_ok=True)
    if (ROOT/'ready.npz').exists():return
    t=time.perf_counter()
    docs,rows,g=groups()
    assert np.array_equal(np.load(OUT/'layout.npz')['gold'],g)
    # Use a dictionary of word forms for speed only. Review-only forms still map
    # to catalog substrings. No evaluation frequencies enter the weighting.
    vect=CountVectorizer(preprocessor=normalize,token_pattern=r'(?u)\b[a-z0-9]{2,}\b',
                         dtype=np.float32,binary=True)
    def seq():
        for fields in [('title','store'),('features','description')]:
            for d in docs:yield ' '.join(words(d[f]) for f in fields)
        for row in rows:
            for r in row['reviews']:yield r['text']
    x=vect.fit_transform(seq()).tocsr()
    strings=vect.get_feature_names_out()
    # A word casts one vote across its fragments. Minimize collisions without
    # retaining an extra text vocabulary on disk.
    frag=HashingVectorizer(analyzer='char',ngram_range=(4,5),alternate_sign=False,binary=True,
        n_features=2**22,dtype=np.float32,norm='l1',lowercase=False)
    enc=frag.transform('^'+s+'$' for s in strings)
    print('index',x.shape,round(time.perf_counter()-t,1),flush=True)
    def convert(y):
        a=(y@enc).tocsr()
        a.data=np.minimum(1.,a.data)
        a.sort_indices()
        return a
    head=convert(x[:50000])
    body=convert(x[50000:100000])
    df=(head+body).getnnz(0)
    keep=(df>0)&(df<2500)
    for name,mat in [('title',head),('body',body)]:
        sp.save_npz(ROOT/(name+'.npz'),mat[:,keep],compressed=False)
    rv=convert(x[100000:])[:,keep]
    q=sum(rv[j::5] for j in range(5)).tocsr()
    q.sort_indices()
    sp.save_npz(ROOT/'query.npz',q,compressed=False)
    np.savez(ROOT/'ready.npz',seconds=time.perf_counter()-t,df=df[keep])
    print('ready',q.shape,round(time.perf_counter()-t,1),flush=True)

def learn(q,fields,g,fit):
    u=q[fit].copy()
    u.data.fill(1)
    freq=u.getnnz(0)
    result=[]
    for a in fields:
        prob=(a.getnnz(0)+.5)/50001.
        h=u.multiply(a[g[fit]]).getnnz(0)
        # Empirical Bayes log lift against an accidental catalog match.
        # A square-root prior permits previously unseen rare strings to contribute.
        val=np.log((h+5*np.sqrt(prob))/((freq+5)*prob)).clip(0,10)
        result.append(val.astype('f'))
    return result

def search():
    build()
    path=ROOT/'search.npz'
    if path.exists():return
    t=time.perf_counter()
    q=sp.load_npz(ROOT/'query.npz')
    fields=[sp.load_npz(ROOT/(f+'.npz')) for f in ['title','body']]
    g=np.load(OUT/'layout.npz')['gold']
    fold=np.load(OUT/'crossfit.npz')['fold']
    ranks=np.empty((len(g),300),'i')
    scores=np.empty(ranks.shape,'f')
    fit_seconds=0.
    for k in [4,0,1,2,3]:
        target=ROOT/f'fold{k}.npz'
        train=np.flatnonzero(fold!=k)
        idx=np.flatnonzero(fold==k) if k!=4 else np.arange(N,q.shape[0])
        assert not np.intersect1d(g[train],g[idx]).size
        if not target.exists():
            begin=time.perf_counter()
            w=learn(q,fields,g,train)
            # Saturate repeated word-form matches. Suppress large, diffuse fields.
            p=[]
            for a,scale,weights in zip(fields,[1.,.50],w):
                b=a.copy()
                norm=np.maximum(.2,a.sum(1).A1/np.maximum(1.,a.sum(1).mean()))
                b.data=weights[b.indices]*np.sqrt(b.data)*scale/np.repeat(.7+.3*norm,np.diff(a.indptr))
                p.append(b)
            inv=(p[0]+p[1]).T.tocsr()
            fit=time.perf_counter()-begin
            start=time.perf_counter()
            for i in range(0,len(idx),96):
                r=idx[i:i+96]
                a=q[r]
                a.data=np.sqrt(a.data)
                s=(a@inv).toarray()
                m=np.argpartition(-s,299,axis=1)[:,:300]
                v=np.take_along_axis(s,m,1)
                order=np.lexsort((m,-v),axis=1)
                ranks[r]=np.take_along_axis(m,order,1)
                scores[r]=np.take_along_axis(v,order,1)
            np.savez(target,rank=ranks[idx],score=scores[idx],idx=idx,train=fit,seconds=time.perf_counter()-start,
                     title=w[0],body=w[1])
        z=np.load(target)
        assert np.array_equal(z['idx'],idx)
        ranks[idx],scores[idx]=z['rank'],z['score']
        fit_seconds+=float(z['train'])
        print('fold',k,len(idx),round(float(z['seconds']),1),flush=True)
    v=np.load(ROOT/'fold4.npz')
    np.savez(path,rank=ranks,score=scores,train=float(v['train']),seconds=float(v['seconds']),
             all_fits=fit_seconds,wall=time.perf_counter()-t)

if __name__=='__main__':search()

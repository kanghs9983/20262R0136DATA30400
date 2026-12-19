"""Catalog-external attention instrument, fitted from OTHER buyers.
Use only the disjoint donor products. No particular training query is looked
up in the catalog. Aggregate once per source product and exclude any phrase
that its own listing could have supplied. No identifiers or terms exported."""
import re,time,json
from pathlib import Path
from collections import Counter
import numpy as np
from bridge_embed import R,save
from strong_bank import design,sha
from deep_train import commit
from support_neighborhood import CACHE as NEIGHBORS,AUDIT
from support_result import read,record

D=R/'outside_voice'
D.mkdir(exist_ok=True)
FILE=D/'market.npz'
CAT=Path('data/catalog.json')
TRAIN=Path('data/train_gold.json')
LAY=R/'v257_local_index/layout.npz'
def sources():return [sha(a) for a in (TRAIN,CAT,LAY,NEIGHBORS)]
rx=re.compile('[a-z0-9]+')
def words(text):
    w=rx.findall(text.casefold())
    yield from (t for t in w if len(t)>=3 and not t.isdecimal())
    yield from (u+' '+v for u,v in zip(w,w[1:]) if len(u)+len(v)>=5 and not (u+v).isdecimal())

def build():
    if FILE.exists():
        assert np.load(FILE)['proof'].tolist()==sources()
        return
    start=time.perf_counter()
    g,f,tr,_,_=design()
    src=np.flatnonzero(f==0)
    assert len(src)==3840 and not np.intersect1d(g[src],g[tr]).size
    cat=json.loads(CAT.read_bytes())
    assert len(cat)==50000
    rows={x['query_id']:x for x in json.loads(TRAIN.read_bytes())}
    keys=np.load(LAY)['qids']
    count=Counter()
    for c in cat:count.update(set(words(c['title']))|set(words(c['store'])))
    vocab={t for t,v in count.items() if v<=250}
    background=Counter();direct=Counter();outside=Counter()
    for c in cat:
        body=set(words(c['features']))|set(words(c['description']))
        background.update((body&vocab)-set(words(c['title']))-set(words(c['store'])))
    for i in src:
        item=cat[g[i]]
        group=rows[keys[i]]
        assert group['item_id']==item['item_id']
        own=set().union(*(set(words(item[t])) for t in ('title','store','features','description')))
        claims=set().union(*(set(words(r['text'])) for r in group['reviews']))&vocab
        direct.update(claims&own)
        outside.update(claims-own)
    # Three disjoint channels, 3840 documents vs 50000. Preserve the
    # strongest cue and average votes conditional on the alias opportunity.
    def encode(c):
        brand=set(words(c['store']))&vocab
        title=(set(words(c['title']))&vocab)-brand
        bands=[brand,{t for t in title if ' ' not in t},{t for t in title if ' ' in t}]
        out=[]
        for band in bands:
            u=sorted(band)
            out.extend([np.log1p(len(u)),np.log1p(sum(count[t] for t in u))])
            for bank in (background,direct,outside):
                a=[bank[t]/np.sqrt(count[t]) for t in u]
                out.extend([np.log1p(max(a,default=0)),np.log1p(sum(a))])
        return out
    x=np.asarray([encode(c) for c in cat],'f')
    assert x.shape==(50000,24) and np.isfinite(x).all()
    assert sha(NEIGHBORS)==read(AUDIT)['index']
    # Center against the actual catalog alternatives, excluding the
    # fixed source set from the centering population as well.
    nn=np.load(NEIGHBORS)['nn']
    include=np.ones(50000,bool);include[g[src]]=False
    bg=np.empty_like(x)
    for j in range(0,len(nn),1500):
        sl=slice(j,j+1500)
        ix=nn[sl]
        w=include[ix]
        assert w.any(1).all()
        bg[sl]=np.einsum('bn,bnd->bd',w.astype('f'),x[ix])/w.sum(1,keepdims=True)
        np.testing.assert_allclose(bg[j],x[ix[0,w[0]]].mean(0),atol=1.e-5)
    save(FILE,x=x,bg=bg,src=src,seconds=time.perf_counter()-start,proof=sources(),commit=commit(),
         size=len(vocab),off=len(outside),own=len(direct))
    print('terms, off-listing terms',len(vocab),len(outside),'non-donor coverage by field',
          np.round((x[include][:,[6,14,22]]>0).mean(0),3),'seconds',round(time.perf_counter()-start,2))
if __name__=='__main__':build()

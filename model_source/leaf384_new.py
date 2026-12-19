"""C149 supplement. Only task data. Never train a transfer head on an assessment purchase."""
from leaf384_data import (P,OFF,ROOT,events,partition,design,proof,sha,save,commit,threadpool_limits,
                          vectors,read,L,CAT,verified,guard)
from pathlib import Path
import sys,json,time
import torch
import numpy as np
from sklearn.preprocessing import normalize

LAB=ROOT/'pseudo_expand.npz'
def build():
    verified()
    z=np.load(P)
    assert z['proof'].tolist()==proof()
    sig=[sha(P),sha(Path(__file__)),sha(CAT)]
    if LAB.exists():
        assert np.load(LAB)['sig'].tolist()==sig
        return
    start=time.perf_counter()
    g=design()[0]
    fit,q=partition(2)
    docs=json.loads(Path('data/catalog.json').read_bytes())
    lookup={v['item_id']:i for i,v in enumerate(docs)}
    train={a['query_id']:a for a in json.loads(Path('data/train_gold.json').read_bytes())}
    allowed=np.ones(50000,bool)
    # Only never-labelled catalog rows may be used for the incremental labels.
    allowed[[lookup[x['item_id']] for x in train.values()]]=False
    assert not allowed[g].any()
    keys=np.load(L/'layout.npz')['qids']
    _,leaf=np.unique([train[keys[j]]['category_path'].strip() for j in fit],return_inverse=True)
    digest=lambda r:' '.join(r['text'].casefold().split())
    seen={digest(r) for v in train.values() for r in v['reviews']}
    pool={a['query_id']:a for a in json.loads(Path('data/test_queries.json').read_bytes())}
    ids=np.load(OFF/'inputs.npz')['qids']
    ok=np.array([all(digest(r) not in seen for r in pool[j]['reviews']) for j in ids])
    del docs,lookup,train,pool,seen
    base=read()[0]
    mu=base[fit].mean((0,1))
    y=events('individual',len(ids)*5).reshape(len(ids),5,1024)
    y-=mu
    y/=np.linalg.norm(y,axis=2,keepdims=True).clip(1.e-7)
    a=normalize(events('query',len(ids))-vectors('fit',15199)[fit].mean(0))
    b=normalize(y.mean(1))
    catalog=normalize(np.load(CAT).astype('f').mean(1))
    # Full 50k gallery on CPU. Agreement plus one strictly positive margin in each view.
    selected={}
    count=0
    for j in range(0,len(ids),384):
        rows=np.arange(j,min(len(ids),j+384))
        use=rows[ok[rows]]
        x=torch.tensor(np.vstack([a[use],b[use]]))
        s,i=torch.topk(x@torch.from_numpy(catalog).T,2,dim=1)
        first,second=np.split(i[:,0].numpy(),2)
        confidence=np.minimum(*np.split((s[:,0]-s[:,1]).numpy(),2))
        both=(first==second)&(confidence>0)
        count+=int(both.sum())
        for ix in np.where(both&allowed[first])[0]:
            v=int(first[ix])
            selected[v]=max(selected.get(v,(-1,-1)),(float(confidence[ix]),int(use[ix])))
        if j%3840==0:print('cpu consensus',j,round(time.perf_counter()-start,1),flush=True)
    target=np.array(list(selected))
    assert len(target)>0 and not np.isin(target,g).any()
    # Infer a leaf for sampling only. No membership or leaf input at inference.
    traincat=catalog[g[fit]]
    near=np.vstack([torch.topk(torch.from_numpy(catalog[target[j:j+384]])@torch.from_numpy(traincat).T,
                               5,dim=1).indices.numpy() for j in range(0,len(target),384)])
    cls=np.array([np.bincount(leaf[ix]).argmax() for ix in near])
    query=np.array([selected[k][1] for k in target])
    assert ok[query].all() and len(np.unique(query))==len(query)
    print('eligible agreement, new products, elapsed',count,len(target),round(time.perf_counter()-start,1),flush=True)
    save(LAB,sig=sig,target=target,buyers=y[query],gold_leaf=leaf,leaf=cls,elapsed=time.perf_counter()-start,commit=commit())

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):build()

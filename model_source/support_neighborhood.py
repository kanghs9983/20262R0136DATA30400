"""Outcome-only resolution audit. Are missed targets true neighbors of
accepted products? Compare with other equally ranked items, not the gallery.
No rule or list is derived from the measured labels."""
import json,re,time
from pathlib import Path
import torch
import numpy as np
from graph_inputs import CAT,origin
from support_result import (D,REPORT,read,record,sha,ROUTES,
                            design,V,slate,dest,threadpool_limits,rank,ANCHOR)
from support_incidence import save,commit
from support_transport import FILE,SUMMARY

CACHE=D/'neighbors.npz'
AUDIT=D/'neighborhood.json'
@torch.inference_mode()
def index():
    proof=origin()
    if CACHE.exists():
        assert np.load(CACHE)['proof'].tolist()==proof
        return
    start=time.perf_counter()
    x=torch.as_tensor(np.load(CAT),device='cuda').float().flatten(1)
    assert len(x)==50000
    rows=[]
    for j in range(0,len(x),384):
        s=x[j:j+384]@x.T
        s[:,j:j+len(s)].fill_diagonal_(-torch.inf)
        rows.append(s.topk(100,1).indices.int().cpu().numpy())
    nn=np.vstack(rows)
    assert not (nn==np.arange(len(x))[:,None]).any()
    assert (np.diff(np.sort(nn),axis=1)>0).all()
    save(CACHE,nn=nn,proof=proof,seconds=time.perf_counter()-start,commit=commit())
    print('local catalog index ready',flush=True)

def diagnose():
    index()
    a=read(REPORT)
    assert sha(FILE)==read(SUMMARY)['sha']
    g,_,tr,_,_=design()
    docs=json.loads(Path('data/catalog.json').read_bytes())
    norm=lambda s:' '.join(re.findall('[a-z0-9]+',s.casefold()))
    assert len({norm(x['title']) for x in docs})==len(docs)==50000
    names=[norm(d['store']) for d in docs]
    table={s:i+1 for i,s in enumerate(sorted(set(names))) if s}
    store=np.array([table.get(s,0) for s in names])
    nn=np.load(CACHE)['nn']
    data=np.load(slate('race'))
    q,p,k=(data[t] for t in ('q','p','k'))
    assert np.array_equal(q,np.tile(tr,2))
    gold=g[q]
    correct=(p==gold[:,None])&~k
    order=np.load(ANCHOR)['orders'][-1]
    depth=rank(gold,np.take_along_axis(p,order,1))
    cohort=correct.any(1)&(depth>=21)&(depth<=50)
    old={}
    for n in ROUTES:
        assert a[n]['sha']==sha(dest(n))
        z=np.load(dest(n))
        assert np.array_equal(q,z['q'])
        old[n]=z['pred'][0]
        for top in [*z['pred'][[0,1,-1]],np.load(FILE)[n][-1]]:
            cohort&=~(top==gold[:,None]).any(1)
    data={'index':sha(CACHE),'cohort':sha(FILE)}
    for v,ix in zip(V,np.split(np.arange(len(q)),2)):
        r=ix[cohort[ix]]
        anchor=old['race'][r]
        y=gold[r]
        idx=order[r,20:50]
        nearby=np.take_along_axis(p[r],idx,axis=1)
        other=~np.take_along_axis(k[r],idx,axis=1)&(nearby!=y[:,None])
        for top in old.values():
            other&=~(nearby[:,:,None]==top[r,None,:]).any(2)
        assert (other.sum(1)>0).all()
        ref=np.c_[y,nearby]
        def measure(x):
            rate=(x[:,1:]&other).sum(1)/other.sum(1)
            d=x[:,0].astype(float)-rate
            return [int(x[:,0].sum()),float(rate.sum()),float(d.mean()),float(d.std(ddof=1)/np.sqrt(len(d)))]
        match=(store[ref][:,:,None]==store[anchor][:,None,:])&(store[ref][:,:,None]>0)
        entry={'n':len(r),'store_available':int((store[y]>0).sum()),'shared_store':measure(match.any(2))}
        for m in [1,10,50,100]:
            # Anchor-to-item is the direction an inference rule could use.
            outward=(nn[anchor][:,:,:m].reshape(len(r),1,-1)==ref[:,:,None]).any(2)
            inward=(nn[ref][:,:,:m,None]==anchor[:,None,None,:]).any((2,3))
            entry[str(m)]=dict(out=measure(outward),reverse=measure(inward),both_directions=measure(outward&inward))
        print(v,len(r),'store',np.round(entry['shared_store'],3),'neighbors',
              [np.round(entry[str(m)]['out'][:2],1).tolist() for m in (1,10,50,100)],flush=True)
        data[v]=entry
    if AUDIT.exists():assert read(AUDIT)==data
    else:record(AUDIT,data)

if __name__=='__main__':
    with threadpool_limits(2):diagnose()

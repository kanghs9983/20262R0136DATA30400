"""Reuse the original graph input table. Extend only missing cold pairs."""
import time
import numpy as np
from paired_mirrors import ROOT,NEST,parts,source,dest,verify_block,learn
from graph_inputs import key,FILE,sha,origin,save,extract,threadpool_limits,design
from fixed_lane import instrument

EXTRA=ROOT/'extra.npz'

def memory():
    return [source(i,u) for i,u in parts() if u%2==0]

def inputs():
    return [sha(FILE)]+[sha(name) for name in memory()]

def extend():
    if EXTRA.exists():return
    start=time.perf_counter()
    cache=np.load(FILE)
    assert cache['proof'].tolist()==origin()
    select=[]
    for name in memory():
        a=np.load(name)
        select.append(key(a['q'],a['p'][:,:50])[~a['k'][:,:50]])
    keys=np.unique(np.concatenate(select))
    known=cache['keys']
    extra=np.setdiff1d(keys,known,assume_unique=True)
    # Exercise the identical extraction path on deterministic old items.
    sample=np.linspace(0,len(known)-1,256,dtype=int)
    items=np.r_[extra,known[sample]]
    x=extract(items)
    np.testing.assert_allclose(x[len(extra):],cache['x'][sample],atol=1.e-6,rtol=1.e-5)
    elapsed=time.perf_counter()-start
    save(EXTRA,keys=extra,x=x[:len(extra)],proof=inputs(),seconds=elapsed)
    print('new / replayed / seconds',len(extra),len(sample),round(elapsed,1),flush=True)

def paired(i):
    q,p,k,s,original=instrument(i)
    block=learn(i)
    chunks=[];receipts=[]
    for a,u in parts():
        if a!=i:continue
        rows,cp,expected=verify_block(i,u,block)
        z=np.load(dest(i,u))
        assert z['proof'].tolist()==expected
        for key,v in zip(('q','p','prior','k'),rows):assert np.array_equal(z[key],v)
        receipts.append(sha(dest(i,u)))
        chunks.append([z[name] for name in ('q','p','k','score')])
    who,items,mask,val=[np.concatenate(col) for col in zip(*chunks)]
    assert np.array_equal(q,who)
    assert not np.any((p[:,:,None]==items[:,None,:])&(k[:,:,None]!=mask[:,None,:]))
    return q,((p,k,s),(items,mask,val)),original,receipts

if __name__=='__main__':
    with threadpool_limits(2):extend()

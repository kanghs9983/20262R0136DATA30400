"""How much can a legal, reference-blind decision cover? Fit-only audit.
Paired conditions are outcomes to decompose and never a predictor.
"""
import sys,json
from pathlib import Path
import numpy as np
from attainable_lists import read,F,D
from frontier_market import INDEX,source,design,sha,threadpool_limits
from universe_event_rank import OUTPUT,dep
from chance_panel import banks
from open_universe import META
OUT=F/'role_crossing.json'

def run(check):
    z=np.load(D/'recleared.npz')
    assert sha(D/'recleared.npz')==read(F/'recleared_result.json')['sha']
    assert z['tags'][0]=='combined'
    g,f,tr,b,h=design()
    q=z['q']
    n=len(tr)
    assert np.array_equal(q,np.tile(tr,2)) and n==7679
    gold=g[tr]
    assert len(np.unique(gold))==n
    assert not np.intersect1d(gold,np.load('outputs/v257_local_index/layout.npz')['gold'][-4800:]).size
    masks,dig=banks()
    assert np.load(META)['bank'].tolist()==dig
    bank=masks[:,4]
    ref=bank[:,h[tr],gold]
    assert ref.shape==(2,n) and (ref.sum(0)==1).all()
    raw=np.load(INDEX)
    assert raw['source'].tolist()==source()
    independent=np.load(OUTPUT)
    assert independent['proof'].tolist()==dep() and np.array_equal(independent['q'],tr)
    assert np.array_equal(independent['items'][-1],raw['p'][:,300:])
    # One reference-invariant scorer already frozen over the full catalog.
    blind=independent['items'][-1]
    att=(blind==gold[:,None])
    rank=np.where(att.any(1),1+att.argmax(1),301)
    output=dict(lock=sha(D/'recleared.npz'),blind=sha(OUTPUT),current=sha(INDEX))
    row=np.arange(n)
    for t in ['race','link']:
        final=z[t+'_pred'][0].reshape(2,n,10)
        warm=z[t+'_warm'].reshape(2,n,10)
        cold=z[t+'_cold'].reshape(2,n,10)
        for view in (0,1):
            assert bank[view,h[tr,None],warm[view]].all()
            assert not bank[view,h[tr,None],cold[view]].any()
        hit=(final==gold[None,:,None]).any(2)
        right=ref.argmax(0)
        yes=hit[right,row]
        no=hit[1-right,row]
        possible_w=(warm[right,row]==gold[:,None]).any(1)
        possible_c=(cold[1-right,row]==gold[:,None]).any(1)
        assert not (yes&~possible_w).any() and not (no&~possible_c).any()
        d={}
        for name,sel in [('both',yes&no),('none',~yes&~no),('only_reference',yes&~no),('only_cold',~yes&no)]:
            d[name]=dict(n=int(sel.sum()),warm10=int((sel&possible_w).sum()),cold10=int((sel&possible_c).sum()),
                      blind=[int((sel&(rank<=k)).sum()) for k in [1,5,10,50,300]],
                      folds=[int((sel&(b[tr]==k)).sum()) for k in range(4)])
        assert sum(a['n'] for a in d.values())==n
        output[t]=d
        print(t,d)
    if OUT.exists():assert read(OUT)==output
    else:
        assert not check
        with OUT.open('x') as out:json.dump(output,out,indent=2)
if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

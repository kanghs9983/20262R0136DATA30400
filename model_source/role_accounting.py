"""Separate changing eligibility and slot counts from changing evidence.
These are controlled comparisons, not a fit or an inference algorithm.
"""
import json,sys
import numpy as np
from role_crossing import D,F,OUT as PREV,read,sha,design,OUTPUT,banks,threadpool_limits
from open_universe import META
OUT=F/'role_accounting.json'

def run(check):
    prev=read(PREV)
    assert sha(OUTPUT)==prev['blind'] and sha(D/'recleared.npz')==prev['lock']
    g,_,tr,b,h=design()
    z=np.load(D/'recleared.npz')
    q=z['q']
    n=len(tr)
    assert np.array_equal(np.tile(tr,2),q)
    mask,dig=banks()
    assert np.load(META)['bank'].tolist()==dig
    cand=np.load(OUTPUT)['items'][-1]
    assert (np.diff(np.sort(cand,axis=1),axis=1)>0).all()
    actual=(cand==g[tr,None])
    global_rank=np.where(actual.any(1),1+actual.argmax(1),301)
    ref=mask[:,4,h[tr],g[tr]]
    assert ref.shape==(2,n) and (ref.sum(0)==1).all()
    present=mask[:,4,h[tr,None],cand]
    pool=present==ref[:,:,None]
    # Only hold the natural top 300 in RAM. Certify counts through 10.
    assert (pool.sum(2)>=10).all()
    within=np.where(actual.any(1),((pool.cumsum(2))*actual[None]).sum(2),301)
    assert (within>=1).all() and (within<=global_rank).all()
    k=np.arange(n)
    wi=ref.argmax(0)
    results={'proof':sha(PREV),'full_catalog10':int((global_rank<=10).sum())}
    for route in ['race','link']:
        final=z[route+'_pred'][0].reshape(2,n,10)
        outcome=(final==g[tr][None,:,None]).any(2)
        slots=z[route+'_count'][0].reshape(2,n)
        report={}
        for name,idx,board,room in [('warm',wi,'_warm',slots),('cold',1-wi,'_cold',10-slots)]:
            arm=z[route+board].reshape(2,n,10)[idx,k]
            placed=outcome[idx,k]
            rank=within[idx,k]
            take=room[idx,k]
            full=(arm==g[tr,None]).any(1)
            replay=((arm==g[tr,None])&(np.arange(10)<take[:,None])).any(1)
            np.testing.assert_array_equal(replay,placed)
            blind=(rank<=take)
            support=(rank<=10)
            assert not ((global_rank<=10)&~support).any()
            d=dict(filtered10=int(support.sum()),filtered_k=int(blind.sum()),placed=int(placed.sum()),
                   real10=int(full.sum()),slot_cost=int((support&~blind).sum()),
                   new=int((placed&~blind).sum()),lost=int((~placed&blind).sum()),
                   displaced=int((full&~placed).sum()),outside=int((~full).sum()),
                   median_slots=float(np.median(take)),mean_slots=float(take.mean()),
                   by_fold=[int((placed[b[tr]==i].sum()-blind[b[tr]==i].sum())) for i in range(4)])
            d['residue']=d['placed']-d['filtered_k']
            assert d['residue']==d['new']-d['lost']
            report[name]=d
        w,c=report['warm'],report['cold']
        fixed=w['filtered10']-c['filtered10']
        slots=c['slot_cost']-w['slot_cost']
        residual=w['residue']-c['residue']
        gap=w['placed']-c['placed']
        assert gap==fixed+slots+residual
        assert gap==prev[route]['only_reference']['n']-prev[route]['only_cold']['n']
        report['difference']=[fixed,slots,residual,gap]
        results[route]=report
        print(route,report)
    if OUT.exists():assert read(OUT)==results
    else:
        assert not check
        with OUT.open('x') as f:json.dump(results,f,indent=2)
if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

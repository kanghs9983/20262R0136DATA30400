"""Outcome-only union of locked top tens. No policy, identities or scores
are exposed to a learner. Keep the entire denominator and both cold roles."""
import numpy as np
from reader_ceiling import panels
from support_result import ROUTES,V,slate,rank,read,REPORT,record,dest,D,sha,ANCHOR,threadpool_limits
from support_transport import FILE,SUMMARY
import anchor_route as kernel

def run():
    q,p,k,warm,g=panels()
    assert read(SUMMARY)['sha']==sha(FILE)
    r=rank(g,np.take_along_axis(p,np.load(ANCHOR)['orders'][-1],axis=1))
    all_paths=[]
    log={}
    for n in ROUTES:
        assert read(REPORT)[n]['sha']==sha(dest(n))
        assert read(kernel.REPORT)[n]['sha']==sha(kernel.dest(n))
        x=np.load(dest(n))
        y=np.load(kernel.dest(n))
        z=np.load(FILE)
        assert np.array_equal(q,x['q']) and np.array_equal(q,y['q'])
        assert np.array_equal(x['pred'][:2],y['pred'][:2])
        assert np.array_equal(z[n][0],x['pred'][0])
        top=np.stack([*x['pred'][:2],x['pred'][-1],z[n][-1],y['pred'][-1]])
        hit=(top==g[None,:,None]).any(2)
        assert (hit[:,warm]==hit[0,warm]).all()
        all_paths.append(hit)
        entry={}
        for view,ids in zip(V,np.split(np.arange(len(q)),2)):
            ok=hit[:,ids]
            entry[view]=dict(oracle=int(ok.any(0).sum()),
                    exclusive=(ok&(ok.sum(0)==1)).sum(1).tolist(),
                    common_new=int((ok[-1]&ok[2]&~ok[0]).sum()),
                    common_lost=int((~ok[-1]&~ok[2]&ok[0]).sum()))
        log[n]=entry
    a,b=all_paths
    old=a[0]|b[0]
    reachable=a.any(0)|b.any(0)
    for view,ids in zip(V,np.split(np.arange(len(q)),2)):
        before=~warm[ids]&~old[ids]
        after=~warm[ids]&~reachable[ids]
        bins=[1,11,21,51,101,301,302]
        missed=lambda m:np.histogram(r[ids][m],bins)[0].tolist()
        log[view]=dict(oracle=int(reachable[ids].sum()),needed=int(np.ceil(.9*len(ids))-reachable[ids].sum()),
                       remaining_registered=int((~reachable[ids]&warm[ids]).sum()),
                       cold_before=missed(before),cold_after=missed(after))
        print(view,log[view])
    path=D/'frontier.json'
    if path.exists():assert read(path)==log
    else:record(path,log)
if __name__=='__main__':
    with threadpool_limits(2):run()

"""Paired retrospective tests. Never save a hybrid prediction, fit on it or read test data."""
import time,json
import numpy as np
from audit_paired_views import VIEWS,panels,OUT,ROOT,DEST,report,ranks_of,difference
from audit_direct_memory import compare

CMD="python audit_dual.py"
def sources():
    return [np.load(path) for path in [OUT/'witness.npz',ROOT/'v268_reference/scores.npz',
                                      DEST/'dual.npz',DEST/'newbank.npz']]

def evaluate():
    a,b,c,d=sources()
    _,g,base=panels()
    for old,new,key,build in [(a,c,'v273_dual','dual_channel_rank'),(b,d,'v274_bank','dual_bank')]:
        diag={}
        for v in VIEWS:
            known=a[v+'_reference'][g]
            orig,short,full=[ranks_of(x,g) for x in (old[v],new[v+'_old'],new[v])]
            assert known.sum()==2000
            assert np.array_equal(np.sort(old[v],1),np.sort(new[v+'_old'],1))
            if new is d:
                z=np.load(DEST/f'bank_{v}_eval.npz')
                assert np.array_equal(z['query'],np.arange(15999,19999))
                assert a[v+'_reference'][new[v]].all()
                gen=((z['pool']==g[:,None])&z['valid']).any(1)
            else:
                gen=full<=new[v].shape[1]
            assert (new[v+'_score'][:,1:]<=new[v+'_score'][:,:-1]).all()
            diag[v]=dict(available=int(known.sum()),known_hits=int(((full<=10)&known).sum()),
                        cold_hits=int(((full<=10)&~known).sum()),generated=int(gen.sum()),
                        additional_gold=int(((orig>old[v].shape[1])&gen).sum()),
                        external_hits=int(((orig>old[v].shape[1])&(full<=10)).sum()),
                        vs_fixed_pool=difference(full,short),vs_archive=difference(full,ranks_of(base[v],g)))
        print(key,diag)
        timings=dict(train=float(new['train']),seconds=float(new['seconds']),
                     scope='shared fit and inference, excluding prior neural and feature caches')
        cmd=f'python {build}.py && {CMD}'
        for suffix in ['_old','']:
            name=key[:4]+'_same_pool' if suffix else key
            report(name,{v:new[v+suffix] for v in VIEWS},old,cmd,
                   'task-only, prior pool' if suffix else 'task-only, lexical plus new vectors',
                   timings,None if suffix else diag)

def mix(anchor,cat,bank,ctrl):
    out={};details={}
    for v in VIEWS:
        known=ctrl[v+'_reference']
        x=anchor[v]
        active,pos,item,extra,both=compare(x,cat[v][:,:300],known,bank[v],bank[v+'_score'])
        y=x.copy()
        y[active,pos[active]]=item[active]
        assert np.array_equal(x[:,:5],y[:,:5]) and ((x!=y).sum(1)<=1).all()
        assert known[item[active]].all()
        out[v]=y
        details[v]=dict(edited=int(active.sum()),additional=int(extra.sum()),
                        cold_removed=int((~known[x[active,pos[active]]]).sum()))
    return out,details

def check(x,g,y,totals):
    for v,(n,l) in zip(VIEWS,totals):
        r=difference(ranks_of(x[v],g),ranks_of(y[v],g))
        assert (r['new'],r['lost'])==(n,l),r

def run():
    a,b,c,d=sources()
    _,g,base=panels()
    prior,_=mix(base,a,b,a)
    check(prior,g,base,[(14,1),(9,3)])
    for tag,cat,mem in [('v275_catalog',c,b),('v275_reference',a,d),('v275_both',c,d)]:
        trial(tag,base,cat,mem,a,prior)

def trial(tag,base,cat,mem,ctrl,prior):
    t=time.perf_counter()
    out,detail=mix(base,cat,mem,ctrl)
    elapsed=time.perf_counter()-t
    _,g,anchor=panels()
    for v in VIEWS:
        r,s=ranks_of(out[v],g),ranks_of(anchor[v],g)
        for key,m in [('known',ctrl[v+'_reference'][g]),('cold',~ctrl[v+'_reference'][g])]:
            detail[v][key]=difference(r[m],s[m])
        detail[v]['vs_v241']=difference(r,s)
    report(tag,out,prior,CMD,'offline archive only vs v269, locked one-slot rule',
           dict(seconds=elapsed,scope='policy only'),detail)

if __name__=='__main__':
    evaluate()
    run()

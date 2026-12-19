"""Freeze C21 reference occupants, but allow every cold seat to move freely.
No test outcomes are needed to construct the new lists."""
import sys,time
import numpy as np
from frontier_fit import F,ROOT,INDEX,ARMS,out,load,deps,fitpath,commit,design,sha,save,threadpool_limits
from outside_packet import DEST,JOINT,NAMES,V,base,slate,place
from outside_result import freeze as check_prior
from chance_panel import banks

TAGS=['c21','purchase',*ARMS]
def target(mode):return ROOT/f'choices_{mode}.npz'
def fitted(z,folds):
    a=z['prior']
    scores=[a.copy()]
    g,_,tr,b,_=design()
    sig=deps()
    sources=sig+[sha(x) for x in (JOINT,DEST)]
    timing=[(0.,0.),(0.,0.)]
    use=np.isin(b[tr],folds)
    for arm in ARMS:
        delta=np.full_like(a,np.nan)
        fit=apply=0.
        for i in folds:
            file=out(i,arm)
            old=np.load(file)
            assert old['inputs'].tolist()==sig and old['model']==sha(fitpath(i,arm))
            assert np.array_equal(old['train'],tr[b[tr]!=i])
            assert np.array_equal(old['q'],tr[b[tr]==i])
            assert not np.isin(g[old['q']],g[old['train']]).any()
            sources.append(sha(file))
            delta[b[tr]==i]=old['delta']
            fit+=float(old['fit']);apply+=float(old['seconds'])
        assert np.isfinite(delta[use]).all()
        scores.append(a+delta)
        timing.append((fit,apply))
    return np.stack(scores)[:,use],use,sources,timing

def freeze(mode,verify,read_fit=fitted,tags=TAGS,path=target):
    tic=time.perf_counter()
    check_prior(True)
    z=load()
    folds=[0] if mode=='pilot' else list(range(4))
    scores,use,src,timing=read_fit(z,folds)
    assert len(scores)+1==len(tags)
    mask,proof=banks()
    _,_,tr,b,h=design()
    q=tr[use]
    item=z['p'][use]
    live=z['ok'][use]
    now=np.load(DEST);start=np.load(JOINT)
    ix=np.flatnonzero(np.tile(use,2))
    assert np.array_equal(now['q'][ix],np.tile(q,2))
    assert np.array_equal(start['q'][ix],np.tile(q,2))
    memory=np.stack([mask[v,4,h[q]] for v in range(2)])
    sequence=np.where(live[None],scores,-np.inf)
    order=np.argsort(-sequence,axis=2,kind='stable')[:,:,:300]
    raw=np.take_along_axis(item[None],order,2)
    assert (np.diff(np.sort(raw,2),axis=2)>0).all()
    result=dict(proof=[*src,*proof],tags=tags,q=q,where=ix,candidates=item,valid=live,
                time=timing,raw=raw)
    # One mask at a time, never use the other view's opportunity set.
    cold=[];status=[]
    for vi in range(2):
        k=np.take_along_axis(memory[vi],item,1)
        ok=live&~k
        assert ok.sum(1).min()>=10
        j=np.argsort(-np.where(ok[None],scores,-np.inf),axis=2,kind='stable')[:,:,:10]
        cold.append(np.take_along_axis(item[None],j,axis=2))
        status.append(ok)
    c=np.concatenate(cold,1)
    result['cold']=c
    result['eligible']=np.vstack(status)
    for n in NAMES:
        w=start[n+'_warm'][-1,ix]
        count=start[n+'_count'][-1,ix]
        active=np.load(base.dest(n))['active'][ix]
        ownership=place(w,np.full_like(w,50000)+np.arange(10,dtype='i'),active,count)<50000
        anchor=now[n][-1,ix]
        offered=np.stack([place(w,x,active,count) for x in c])
        assert (offered[:,ownership]==anchor[ownership]).all()
        known=np.take_along_axis(memory,anchor.reshape(2,len(q),10),2)
        assert np.array_equal(known.reshape(-1,10),ownership)
        assert (np.diff(np.sort(offered,axis=2),axis=2)>0).all()
        result[n]=np.concatenate([anchor[None],offered])
        result[n+'_warm']=w
        result[n+'_count']=count
    output=path(mode)
    if output.exists():
        old=np.load(output)
        for key,val in result.items():np.testing.assert_array_equal(val,old[key])
    else:
        assert not verify
        save(output,**result,commit=commit(),seconds=time.perf_counter()-tic+float(z['seconds']),peak=z['peak'])
    print('choices locked',mode,len(q),len(tags),flush=True)

if __name__=='__main__':
    with threadpool_limits(3):freeze('pilot' if '--pilot' in sys.argv else 'all','--verify' in sys.argv)

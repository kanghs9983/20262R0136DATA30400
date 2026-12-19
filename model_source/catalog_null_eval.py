"""Anonymous remote calibration, local rankings. Never insert or remove
a product based on labels. All retrospective comparisons follow the freeze."""
import time,sys
import numpy as np
import torch
from filelock import FileLock
from pathlib import Path
from catalog_null import K,D,CACHE,PACKET,JOIN,GPU,save,sha,commit,design,threadpool_limits,origin
from catalog_null_t4 import synthetic,unpack,knots,quantile
from name_test import parent,slate,read,record,describe,update_experiments,log_errors,digest,ci
from support_result import R,V

OUT=D/'locked.npz'
REPORT=D/'outcome.json'
ARMS=['five','independent','correlated']
CMD='python catalog_null.py; T4 catalog_null_t4.py; python catalog_null_eval.py'
def sources():return [sha(p) for p in (CACHE,JOIN,PACKET,GPU)]
def ingest():
    a=np.load(CACHE)
    j=np.load(JOIN)
    r=np.load(GPU)
    assert a['receipt'].tolist()==origin()
    assert j['source']==sha(CACHE) and r['digest']==j['packet']==sha(PACKET)
    assert np.array_equal(np.sort(j['restore']),np.arange(len(a['q'])))
    packet=np.load(PACKET)
    curves=r['curve']
    power=int(r['power'])
    assert power==19 and curves.shape==(len(packet)+1,5,len(knots(power)))
    k=knots(power)
    np.testing.assert_array_equal(r['positions'],k)
    assert (np.diff(curves,axis=2)<=0).all() and np.isfinite(curves).all()
    ix=np.linspace(0,len(packet)-1,6,dtype=int)
    cov=unpack(np.vstack([np.zeros((1,10),packet.dtype),packet[ix]]))
    replay=quantile(synthetic(power),torch.from_numpy(cov).float(),torch.as_tensor(k)).numpy()
    error=np.max(abs(curves[np.r_[0,ix+1]]-replay))
    print('T4 curves replay',error,round(float(r['seconds']),2),flush=True)
    assert error<.001
    return a,curves[0],curves[1:][j['restore']],np.log((k+.5)/(2**power)),r

def calibrated(mx,p,curve,log_tail):
    # Within support sizes the transform is monotone. Break the extremely
    # rare extrapolation ties in original channel order.
    vals=np.stack([np.interp(x,c[::-1],-log_tail[::-1]) for x,c in zip(mx,curve)])
    order=np.argsort(-vals.ravel(),kind='stable')
    items=p.ravel()[order]
    _,hits=np.unique(items,return_index=True)
    return items[np.sort(hits)[:K]]

def lock(verify):
    if not verify and OUT.exists():return
    a,ind,curves,prob,r=ingest()
    t=time.perf_counter()
    raw=a['items']
    mx=a['mx']
    view=np.empty((3,len(raw),K),dtype='u2')
    view[0]=raw[:,-1]
    for i in range(len(raw)):
        for j,c in enumerate((ind,curves[i]),1):
            view[j,i]=calibrated(mx[i],raw[i],c,prob)
    assert np.all(np.diff(np.sort(view,axis=2).astype('i'),axis=2)>0)
    if verify:
        np.testing.assert_array_equal(np.load(OUT)['items'],view)
    else:
        save(OUT,q=a['q'],items=view,source=sources(),commit=commit(),
             seconds=time.perf_counter()-t+float(a['seconds']+r['seconds']),peak=max(float(a['peak']),float(r['peak'])))

def rank(g,p):
    ok=g[...,None]==p
    return np.where(ok.any(-1),ok.argmax(-1)+1,301)

def audit(verify):
    a=np.load(OUT)
    assert a['source'].tolist()==sources()
    g,f,tr,b,_=design()
    np.testing.assert_array_equal(a['q'],tr)
    for tag in ('v401_overlap','v649_protected_origin'):
        t=read(Path('releases',tag,'submission_check.json'))
        assert digest(t['submission'])==t['sha256']['submission']
    initial=rank(g[tr],np.load(R/'joint_arena/gallery.npz')['p'][tr])
    ranks=rank(g[tr],a['items'])
    assert ranks.shape==(3,len(tr))
    summary={}
    # If the tail fits, about 50 items per 50,000 should exceed a 0.001
    # null threshold. Counts are right censored at 300, not extrapolated.
    curve=np.load(GPU)
    mx=np.load(CACHE)['mx']
    curves=curve['curve']
    pos=int(np.argmin(abs(curve['positions']+.5-.001*2**int(curve['power']))))
    for lab,cut in [('iid',curves[:1,:,pos]),('matched',curves[1:,:,pos][np.load(JOIN)['restore']])]:
        above=(mx>=cut[:,:,None]).sum(2)
        summary['tail_'+lab]=dict(median=np.median(above,0).tolist(),clipped=(above>=K).sum(0).tolist())
        print('tail',lab,summary['tail_'+lab],flush=True)
    updates=[]
    logs={}
    qids=np.load(R/'v257_local_index/layout.npz')['qids'][tr]
    for arm,u in zip(ARMS,ranks):
        key='catalog_copula_'+arm
        row=describe(key,u,K,initial,'train_shared','only retrieval, independent of reference masks',
                     CMD,float(a['seconds']),candidate_hit=u<=K)
        row.update(git_commit=str(a['commit']),validation_queries=len(tr),baseline_version='joint_arena_gallery',
                   inference_seconds=float(a['seconds']),gpu_peak_allocated_mib=float(a['peak']))
        updates.append(row)
        logs[key]=[('train_shared',qids,initial,u)]
        stat=dict(top=[int((u<=cut).sum()) for cut in [1,5,10,20,50,100,200,300]],
                  absent_pickups=[int(((u<=cut)&(initial>K)).sum()) for cut in [10,50,100,300]])
        summary[arm]=stat
        print(arm,stat,flush=True)
    for n in ('race','link'):
        assert sha(parent.dest(n))==read(parent.REPORT)[n]['sha']
        base=np.load(parent.dest(n))
        np.testing.assert_array_equal(base['q'],np.tile(tr,2))
        old=rank(g[tr],base['pred'][0].reshape(2,len(tr),10))
        pooled=rank(g[tr],np.load(slate(n))['p'].reshape(2,len(tr),K))
        assert old.shape==pooled.shape==(2,len(tr))
        section={}
        for j,tag in enumerate(ARMS):
            r=ranks[j]
            plus=(r<=10)&(old>10)
            lost=(r>10)&(old<=10)
            outside=(r<=K)&(pooled>K)
            section[tag]=dict(new=plus.sum(1).tolist(),lost=lost.sum(1).tolist(),add300=outside.sum(1).tolist(),
                add10=((r<=10)&(pooled>K)).sum(1).tolist(),union=((pooled<=K)|(r<=K)).sum(1).tolist(),
                restore_only=(plus&(ranks[0]>10)&(ranks[1]>10)).sum(1).tolist())
        summary[n]=section
        print(n,section['correlated'],flush=True)
    summary['paired_vs_iid']=ci((ranks[2]<=10).astype(float)-(ranks[1]<=10))
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if REPORT.exists():assert read(REPORT)==summary
        else:
            assert not verify
            update_experiments(updates)
            for key,log in logs.items():log_errors(key,log)
            record(REPORT,summary)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        verify='--verify' in sys.argv
        lock(verify)
        audit(verify)

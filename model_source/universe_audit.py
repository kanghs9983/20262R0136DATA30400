"""Final first-stage accounting on the same two training-only reference masks.
No test, dev or fixed 4000 scoring. An oracle is never a promoted ranking."""
import sys,json
import numpy as np
from pathlib import Path
from filelock import FileLock
from universe_infer import D,ARMS,LOCK,inputs,sha,weight,manifest,threadpool_limits
from universe_train import GALLERY,groups,design
from catalog_null_eval import rank,read,record,digest,ci,R,V,describe,update_experiments,log_errors,slate
from ownership_losses import JOINT,REPORT as PRIOR

REPORT=D/'outcome.json'
CMD='python universe_cache.py; python universe_train.py; python universe_infer.py; python universe_audit.py'
def count(r):
    return {str(k):int((r<=k).sum()) for k in (1,5,10,20,50,100,200,300)}
def audit(verify):
    import torch
    for tag in ('v401_overlap','v649_protected_origin'):
        a=read(Path('releases',tag,'submission_check.json'))
        assert digest(a['submission'])==a['sha256']['submission']
    z=np.load(LOCK)
    assert z['source'].tolist()==inputs()
    g,f,tr,b,h=design()
    np.testing.assert_array_equal(z['q'],tr)
    assert not np.isin(g[groups()['donor']],g[tr]).any()
    gallery=np.load(GALLERY/'gallery.npz')['p'][tr]
    base=rank(g[tr],gallery)
    ranks=rank(g[tr],z['items'])
    y=g[tr]
    assert ranks.shape==(2,len(y))
    report={'digest':sha(LOCK),'initial':count(base)}
    print('initial',report['initial'],flush=True)
    d=(ranks[1]<=10).astype(float)-(ranks[0]<=10)
    report['vs_conditional']=dict(new=int((d>0).sum()),lost=int((d<0).sum()),ci=ci(d),
        omitted_hits=[int(((base>300)&(r<=10)).sum()) for r in ranks],
        omitted_nominations=[int(((base>300)&(r<=300)).sum()) for r in ranks])
    print('paired',report['vs_conditional'],flush=True)
    assert sha(JOINT)==read(PRIOR)['sha']
    prior=np.load(JOINT)
    np.testing.assert_array_equal(prior['q'],np.tile(tr,2))
    ids=np.load(R/'v257_local_index/layout.npz')['qids'][tr]
    logs={};updates=[]
    for j,t in enumerate(ARMS):
        result=report[t]={'recall_count':count(ranks[j])}
        print(t,result['recall_count'],flush=True)
        train=torch.load(weight(t),weights_only=True,map_location='cpu')
        sec=float(z['seconds'])
        key='universe_retrieval_'+t
        row=describe(key,ranks[j],300,base,'train_shared','first stage only vs joint_arena_gallery',
                     CMD,sec+train['fit'],candidate_hit=ranks[j]<=300)
        row.update(git_commit=str(z['commit']),validation_queries=len(tr),train_seconds=train['fit'],
                   inference_seconds=sec,gpu_peak_allocated_mib=max(train['peak'],float(z['peak'])),
                   baseline_version='joint_arena_gallery')
        updates.append(row)
        logs[key]=[('train_shared',ids,base,ranks[j])]
        for n in ('race','link'):
            a=np.load(slate(n))
            np.testing.assert_array_equal(a['q'],prior['q'])
            top=prior[n+'_pred'][-1].reshape(2,len(tr),10)
            old=rank(y,top)
            roster=a['p'].reshape(2,len(tr),300)
            pool=rank(y,roster)
            miss=old>10
            hit=ranks[j]<=10
            recover=miss&hit
            lost=(~miss)&(~hit)
            only=(ranks[1-j]>10)&recover
            known=((roster==y[None,:,None])&a['k'].reshape(2,len(tr),300)).any(2)
            detail=dict(new=recover.sum(1).tolist(),lost=lost.sum(1).tolist(),
                        new_inside=(recover&(pool<=300)).sum(1).tolist(),
                        new_inside_warm=(known&recover).sum(1).tolist(),unique=only.sum(1).tolist(),
                        outside_10=(recover&(pool>300)).sum(1).tolist(),
                        outside_300=((ranks[j]<=300)&(pool>300)).sum(1).tolist(),
                        union=((ranks[j]<=300)|(pool<=300)).sum(1).tolist())
            print(n,detail,flush=True)
            result[n]=detail
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if REPORT.exists():assert read(REPORT)==report
        else:
            assert not verify
            update_experiments(updates)
            for key,x in logs.items():log_errors(key,x)
            record(REPORT,report)
if __name__=='__main__':
    with threadpool_limits(2):audit('--verify' in sys.argv)

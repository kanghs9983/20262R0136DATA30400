"""Rebuild C113 identically, read the final candidate assignments, then account."""
from pathlib import Path
import sys,time
import numpy as np
from scipy.special import log_softmax
from endpoint_train import (task,restack,ARMS,DIR,design,sha,measure,predictions,seal,
                            path,save,threadpool_limits,commit,D)
from study_registry import register
from frontier_audit import F,read,record,rank,ci,contrast
VIEWS=['race_main','race_alternate','link_main','link_alternate']
TAGS=['c113',*ARMS]
def trial(i,check):
    tic=time.perf_counter()
    ds=task(i)
    raw=np.load(predictions(i))
    assert raw['files'].tolist()==[sha(path(j,t)) for j in range(i*2,i*2+2) for t in ARMS]
    assert raw['src'].tolist()==seal(i) and np.array_equal(raw['q'],ds['q'])
    old=np.load(D/'court_reader_held.npz')
    menus=ds['items']
    before=restack(ds)
    starts=old['top'][:,0][:,ds['loc']]
    proposals=[]
    scores=[]
    for k,items in enumerate(menus):
        origin=starts[k]
        row,col,ix=np.where(origin[:,:,None]==items[:,None,:10])
        assert np.all(ix<ds['cap'][k,row])
        assert np.array_equal(np.bincount(row,minlength=len(items)),ds['cap'][k])
        result=[];arm=[]
        moves=[32*measure(u-ds['learned'],ds['cat'],items) for u in raw['u']]
        for logit in [before[k],*[before[k]+m for m in moves]]:
            order=np.argsort(-logit,axis=1,kind='stable')
            top=origin.copy()
            top[row,col]=items[row,order[row,ix]]
            assert (np.diff(np.sort(top,1),axis=1)>0).all()
            result.append(top)
            arm.append(logit)
        proposals.append(result)
        scores.append(arm)
    table=np.array(proposals)
    logits=np.array(scores)
    np.testing.assert_array_equal(old['top'][:,-1][:,ds['loc']],table[:,0])
    prefix='endpoint_'+str(i)
    snap=DIR/(prefix+'.npz')
    data=dict(top=table,score=logits,q=ds['q'],proof=[sha(Path(__file__)),sha(predictions(i))])
    if snap.exists():
        snapdata=np.load(snap)
        for k,v in data.items():np.testing.assert_array_equal(snapdata[k],v)
    else:
        assert not check
        save(snap,**data,commit=commit(),seconds=time.perf_counter()-tic+raw['times'].sum())
    report={'seal':sha(snap)}
    g=design()[0][ds['q']]
    live=ds['y']
    d=np.zeros((4,len(TAGS),len(g)),dtype=int)
    cmd=' && '.join('python '+s+'.py '+str(i) for s in ['endpoint_states','endpoint_train','endpoint_trial'])
    for k,v in enumerate(VIEWS):
        hits=np.array([rank(g,p) for p in table[k]])
        d[k]=(hits<=10).astype(int)-(hits[:1]<=10)
        assert not d[k,:,~live[k].any(1)].any()
        post=rank(g,menus[k])
        benefit=log_softmax(logits[k],axis=2)
        info={}
        for j,t in enumerate(TAGS):
            pair=lambda n:(hits[n],table[k,n])
            value=contrast(pair(j),pair(0))
            gain=d[k,j]==1
            ll=((benefit[j]-benefit[0])*live[k]).sum()
            value.update(ll=round(float(ll),4),mid=int((gain&(post>10)&(post<=20)).sum()),
                        deep=int((gain&(post>20)&(post<=50)).sum()),early_lost=int(((d[k,j]<0)&(post<=5)).sum()))
            info[t]=value
        report[v]=info
        print(v,[(n['hits'],n['new'],n['lost'],n['net'],n['mid'],n['deep'],n['ll']) for n in info.values()],flush=True)
        register(out=F/(prefix+'_'+v+'.json'),key=prefix+'_'+v+'_',scope='train_'+v,
                 tags=TAGS,q=ds['q'],ranks=hits,width=10,notes={'result':info,'sha':sha(snap)},
                 command=cmd,compute=float(np.load(snap)['seconds']),peak=float(raw['peak']),check=check)
    passed=True
    for k,route in enumerate(['race','link']):
        pair=d[k*2:k*2+2]
        assert np.all(np.abs(pair).sum(0)<=1)
        net=pair.sum((0,2)).tolist()
        two=lambda name:sum(report[v]['anchored'][name] for v in VIEWS[k*2:k*2+2])
        out=dict(net=net,interval=ci(pair[:,-1].sum(0)),middle=two('mid')+two('deep'),ll=two('ll'))
        report[route]=out
        passed &= net[-1]>max(net[:-1]) and out['middle']>0 and out['ll']>0
        print(route,out)
    report['advance']=bool(passed)
    dst=F/(prefix+'_decision.json')
    if dst.exists():assert read(dst)==report
    else:
        assert not check
        record(dst,report)
    print('endpoint gate',bool(passed))
if __name__=='__main__':
    with threadpool_limits(2):trial(int(sys.argv[1]),'--verify' in sys.argv)

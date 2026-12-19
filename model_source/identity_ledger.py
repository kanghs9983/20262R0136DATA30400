"""Register only measured local comparisons, independent of champion logs."""
import json
import numpy as np
from identity_control import D,N,L,R,VIEWS,sha
from retrieval_audit import describe,update_experiments
from audit_local_index import log_errors
from filelock import FileLock

def register(key,command,rev,names,where,ranks,top,groups,baselines,seconds,peak=None):
    assert len(ranks)==len(names) and len(where)==ranks.shape[1]
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        stamp=D/f'{key}_logged.json'
        if stamp.exists():return
        rows=[];events={}
        ids=np.load(L/'layout.npz')['qids'][where]
        for j,name in enumerate(names):
            exp=key+'_'+name
            base=baselines[j]
            for part,ix in groups.items():
                a,b=ranks[j,ix],ranks[base,ix]
                d=describe(exp,a,300,b,part,'internal only, not vs v649',command,seconds)
                d.update(validation_queries=len(a),baseline_version=key+'_'+names[base],
                         changed_queries=int((np.sort(top[j,ix])!=np.sort(top[base,ix])).any(1).sum()),
                         git_commit=rev)
                if peak is not None:d['gpu_peak_allocated_mib']=peak
                rows.append(d)
                events.setdefault(exp,[]).append((part,ids[ix],b,a))
        update_experiments(rows)
        for exp,parts in events.items():log_errors(exp,parts)
        rec=dict(rows=len(rows),events=sum(d['validation_queries'] for d in rows),rev=rev)
        stamp.write_text(json.dumps(rec,indent=2),encoding='utf8')
        print(key,rec)

def partitions():
    return dict(zip(('development_main','development_alternate'),np.split(np.arange(1600),2)))

def start():
    cmd='python claim_roles.py && python identity_control.py && python role_challenge.py && python role_challenge.py --all && python identity_probe.py'
    probe=json.loads((D/'probe.json').read_bytes())
    parts=[np.load(D/f'test{j}.npz') for j in range(4)]
    def join(k,axis=1):return np.concatenate([a[k] for a in parts],axis=axis)
    where=join('rows',0)
    register('identity_fit',cmd,probe['provenance'],probe['views'],where,join('ranks'),join('top'),
             {'fit_omitted':np.arange(len(where))},[0]*5,probe['seconds'])
    info=json.loads((D/'decision.json').read_bytes())
    assert info['sha']==sha(D/'locked.npz')
    z=np.load(D/'locked.npz')
    anchor=np.load(D/'anchor.npz')
    where=anchor['rows']
    g=np.load(L/'layout.npz')['gold'][where]
    ranked=np.take_along_axis(anchor['p'][None],z['order'],axis=2)
    match=ranked==g[None,:,None]
    ranks=np.where(match.any(2),match.argmax(2)+1,301)
    for v,sl in zip(VIEWS,partitions().values()):
        assert [int((r[sl]<=10).sum()) for r in ranks]==list(info[v]['hits'].values())
    register('identity_dev',cmd+' && python role_challenge.py --dev && python identity_decision.py',
             info['commit'],list(z['name']),where,ranks,ranked[:,:,:10],partitions(),[0,0,1,1,1,1],info['seconds'])

if __name__=='__main__':start()

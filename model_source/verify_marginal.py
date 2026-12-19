"""Reconcile all per-query events and experiment records against the
locked local lists, without exporting any identifiers or opening test data."""
import csv,json
from pathlib import Path
import numpy as np
from hashlib import sha256
from collections import Counter

R=Path('outputs')
def read(f):return json.loads(f.read_bytes())
def check(file,digest):
    assert sha256(file.read_bytes()).hexdigest()==digest

def run():
    for name in ('v401_overlap','v649_protected_origin'):
        a=read(Path('releases',name,'submission_check.json'))
        check(Path(a['submission']),a['sha256']['submission'])
    ref=np.load(R/'v257_local_index/layout.npz')
    hold=ref['gold'][-4800:]
    data=R/'marginal_competition'
    z=read(data/'result.json')
    fixed=data/'frozen.npz'
    check(fixed,z['sha'])
    calls=np.load(fixed)
    expected={}
    for name in ('race','link'):
        root=R/'continuation'
        for variant,file,report in [('',root/f'locked_{name}.npz',root/'outcome.json'),
                                    ('duel_',root/f'duel_{name}.npz',root/'duel.json'),
                                    (None,fixed,data/'result.json')]:
            metrics=read(report)[name]
            if variant is not None:
                check(file,metrics['sha'])
                a=np.load(file)
                prefix='continuation_'+variant+name+'_'
                top,tags=a['pred'],a['names']
                q=a['q']
            else:
                prefix='marginal_'+name+'_'
                top,tags=calls[name],calls['tags']
                assert np.array_equal(q,np.load(data/(name+'.npz'))['q'])
                assert np.array_equal(top[:2],prev[[0,-1]])
            assert not np.isin(ref['gold'][q],hold).any()
            assert np.array_equal(q[:7679],q[7679:]) and len(np.unique(ref['gold'][q]))==7679
            assert (np.diff(np.sort(top,axis=2),axis=2)>0).all() and top.shape[1:]==(15358,10)
            prev=top
            hit=(top==ref['gold'][q][None,:,None]).any(-1).astype('i1')
            for v,ids in zip(('main','alternate'),np.split(np.arange(len(q)),2)):
                for j,t in enumerate(tags):
                    h=hit[j,ids];b=hit[0,ids]
                    key=(prefix+t,v)
                    actual=[h.sum(),(h>b).sum(),(h<b).sum()]
                    assert actual==[metrics[v][t][x] for x in ('hits','new','lost')]
                    expected[key]=(b,h,ref['qids'][q[ids]])
    assert len(expected)==56 and all(len(a)==7679 for a,_,_ in expected.values())
    ledger(expected,(b'continuation_',b'marginal_'))

def ledger(expected,prefixes):
    rows=Counter()
    with (R/'experiments.csv').open(encoding='utf-8-sig',newline='') as f:
        for x in csv.DictReader(f):
            k=x['experiment'],x['partition']
            if k not in expected:continue
            rows[k]+=1
            b,h,_=expected[k]
            assert int(x['validation_queries'])==len(b)
            assert np.isclose(float(x['r10']),h.mean()) and not x['kaggle_r10']
            assert [int(x[t]) for t in ('new_hits','lost_hits','delta_hits')]==[(h>b).sum(),(h<b).sum(),int(h.sum())-int(b.sum())]
    assert len(rows)==len(expected) and set(rows.values())=={1}
    count=Counter()
    with (R/'error_analysis.csv').open('rb') as f:
        for line in f:
            if not line.startswith(prefixes):continue
            x=next(csv.reader([line.decode('utf-8')]))
            k=tuple(x[:2])
            if k not in expected:continue
            b,h,ids=expected[k];i=count[k]
            assert x[2]==str(ids[i]) and list(map(int,x[3:7]))==[b[i],h[i],h[i]>b[i],h[i]<b[i]]
            count[k]+=1
    assert set(count)==set(rows) and all(count[k]==len(a) for k,(a,_,_) in expected.items())
    print('matched experiments',len(rows),'query rows',sum(count.values()),'releases',2)
if __name__=='__main__':run()

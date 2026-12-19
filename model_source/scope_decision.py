"""Test the combined learner against the prior chained system on the same 64.
The repeated 800 and historical 4000 are never opened here.
"""
import json,subprocess
import numpy as np
from scope_fit import D,design,rank,RACE,LINK,sha,threadpool_limits
from scope_system import run,W
from arena_eval import metric,ci,ledger
from link_end import score
from strong_match import common,bins

def read(path):
    return json.loads(path.read_bytes())

def record(path,out):
    assert not path.exists()
    path.write_text(json.dumps(out,indent=2),encoding='utf8')
    return out

CMD='python scope_fit.py && python scope_residual.py && python scope_system.py && python scope_decision.py'
ORDER=['coupled','rotated']
def route(stage,arm,q,p,k):
    g,f,tr,b,h=design()
    out=np.empty_like(p)
    valid=np.zeros(len(p),bool)
    elapsed=peak=0.
    for i in (range(4) if stage=='train' else [4]):
        z=np.load(D/f'{arm}{i}.npz')
        assert z['model']==sha(D/f'{arm}{i}.pt')
        assert not np.isin(g[z['ev']],g[z['q']]).any()
        assert np.array_equal(np.unique(z['q']),tr[b[tr]!=i])
        if stage=='train':
            assert (b[z['ev']]==i).all() and (f[z['q']]<3).all()
        else:assert (f[z['ev']]==3).all()
        zz=z['p']
        idx=np.argsort(-z['score'],axis=1,kind='stable')
        assert idx.shape==(len(zz),W) and np.isfinite(z['score']).all()
        ordered=np.c_[np.take_along_axis(zz[:,:W],idx,1),zz[:,W:]]
        for dst,sub in zip(np.split(np.arange(len(q)),2),np.split(np.arange(len(zz)),2)):
            ids=dst[np.searchsorted(q[dst],z['ev'][sub])]
            assert np.array_equal(q[ids],z['ev'][sub]) and not valid[ids].any()
            valid[ids]=1
            out[ids]=ordered[sub]
            assert np.array_equal(np.sort(p[ids,:W]),np.sort(zz[sub,:W]))
            assert np.array_equal(np.sort(np.where(k[ids,:W],p[ids,:W],-1)),np.sort(
                np.where(z['k'][sub,:W],zz[sub,:W],-1)))
            assert np.array_equal(p[ids,W:],zz[sub,W:])
        elapsed+=float(z['seconds']+z['infer'])
        peak=max(peak,float(z['peak']))
    assert valid.all()
    return out,elapsed,peak

def summarize(stage,arms,key):
    path=D/(key+'.json')
    if path.exists():return read(path)
    base=np.load(RACE/f'slate_{stage}.npz')
    q,p,k=[base[n] for n in ('q','p','k')]
    truth=design()[0][q]
    ok=p==truth[:,None]
    role=np.where(ok.any(1),(k&ok).any(1).astype(int),-1)
    names=['original','linked',*arms]
    if stage=='train':
        a,b=[np.load(D/f'scope_base_{r}.npz') for r in ('race','link')]
        assert np.array_equal(a['q'],q) and np.array_equal(b['q'],q)
        r,t=([a[n][1],b[n][1]] for n in ['r','top'])
    else:
        aa=[score(x) for x in [RACE,LINK]]
        assert all(np.array_equal(x[0],q) for x in aa)
        r=[rank(truth,x[3]) for x in aa]
        t=[x[3][:,:10] for x in aa]
    elapsed=peak=0.
    for arm in arms:
        order,cost,mem=route(stage,arm,q,p,k)
        elapsed+=cost;peak=max(peak,mem)
        r.append(rank(truth,order));t.append(order[:,:10])
    r,t=np.stack(r),np.stack(t)
    d=(r<=10).astype(int)
    assert np.array_equal(r>W,np.broadcast_to(r[0]>W,r.shape))
    groups=dict(zip(['main','alternate'],np.split(np.arange(len(q)),2)))
    data={}
    for v,sub in groups.items():
        m=metric(r,t,0,sub,role)
        data[v]=dict(zip(names,m))
        for arm,a in enumerate(m):
            a['r300']=float(np.mean(r[arm,sub]<=300))
            a['bins']=bins(r[arm,sub])
            a['common']=float(common(t[0,sub],t[arm,sub]).sum(1).mean())
            a['cold_recovery']=[]
            for low,hi in [(11,20),(21,50),(51,64)]:
                sel=sub[(role[sub]==0)&(r[0,sub]>=low)&(r[0,sub]<=hi)]
                a['cold_recovery'].append([int(d[arm,sel].sum()),len(sel)])
        print(key,v,[(a['hits'],a['new'],a['lost']) for a in m],flush=True)
    data['intervals']={l:ci((d[2]-d[j]).reshape(2,-1).mean(0)) for j,l in enumerate(names) if j!=2}
    # Require a real gain over the strongest chain on both masks and over the
    # alignment control. Report the latter interval even if inconclusive.
    delta=(d[2:3]-d).reshape(len(names),2,-1).sum(2)
    threshold=1 if stage=='train' else 20
    data['advance']=bool(np.all(delta[:2]>=threshold) and len(arms)==2 and
        (delta[3]>0).all() and data['intervals']['original'][0]>0 and
        (stage=='train' or min(x[0] for x in data['intervals'].values())>0))
    print(data['intervals'],data['advance'],flush=True)
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    ledger.D=D
    ledger.register(key,CMD,rev,names,q,r,t,groups,[0]*len(names),elapsed,peak)
    return record(path,data)

def main():
    run('coupled',range(4))
    run('rotated',range(4))
    if summarize('train',ORDER,'scope_joint_train')['advance']:
        for arm in ORDER:run(arm,[4])
        summarize('reserve',ORDER,'scope_joint_reserve')
if __name__=='__main__':
    with threadpool_limits(2):main()

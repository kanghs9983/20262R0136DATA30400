"""Swap only the final reader's training population. Do not change its inference,
architecture, budget, folds, natural positive requirement or checkpoint criterion.
Held-out masks and held prior stay identical to the deployed reader's inputs."""
import numpy as np
import torch
from scope_fit import D,RACE,Inputs,fit,design,train_inputs,WIDTH,source,threadpool_limits,sha
from scope_residual import contest
from scope_decision import read,record
from scope_shift import measure
from nest_panels import ROOT,folder
from bridge_nested import folder as two
from bridge_fit import VIEWS,BASE
from strong_match import common
from local_history import SLOTS
from bridge_embed import R,N
from nest_material import marks

CMD='python nest_replay.py'
def training(i):
    g,f,tr,b,h=design()
    raw=train_inputs(i)
    q,p,s,k=raw
    new=np.full_like(p,-1)
    z=np.full_like(s,np.nan)
    a=np.zeros_like(k)
    for j in range(4):
        if j==i:continue
        src=np.load(ROOT/f'outer{i}_learn{j}.npz')
        ix=b[q]==j
        assert np.array_equal(q[ix],src['q'])
        assert not np.isin(g[q[ix]],g[tr[b[tr]==i]]).any()
        pair=sorted(set(range(4))-{i,j})
        for arm in ['marks','age']:
            path=ROOT/(''.join(map(str,pair))+arm+'.npz')
            proof=np.load(path)
            assert proof['model']==sha(path.with_suffix('.pt'))
            assert np.isin(b[proof['q']],pair).all() and np.isin(b[proof['train']],pair).all()
        before=np.concatenate([np.load(two(i)/f'train{v}{u}.npz')['p'][:,:64]
            for v in VIEWS for u in [2*j,2*j+1]])
        assert np.array_equal(before[:,:WIDTH],p[ix])
        assert np.array_equal(np.sort(before),np.sort(src['p']))
        new[ix]=src['p'][:,:WIDTH];z[ix]=src['prior'][:,:WIDTH];a[ix]=src['k'][:,:WIDTH]
    assert (new>=0).all() and np.isfinite(z).all() and not np.isin(b[q],[i]).any()
    return raw,(q,new,z,a)

def drift():
    path=D/'reconstruction.json'
    if path.exists():return read(path)
    g,f,tr,b,h=design()
    u=source(RACE,'train')
    raw=[];actual=[];matched=[];views=[]
    for i in range(4):
        x,y=training(i)
        q=x[0]
        n=len(q)//2
        v=np.repeat([0,1],n)
        ids=np.searchsorted(tr,q)+v*len(tr)
        assert np.array_equal(u[0][ids],q)
        raw.append(x);matched.append(y);actual.append(tuple(a[ids] for a in u))
        views.append(v)
    def concatenate(lst):return tuple(np.concatenate(a) for a in zip(*lst))
    base=concatenate(raw)
    new=concatenate(matched)
    goal=concatenate(actual)
    views=np.concatenate(views)
    result={}
    for v,view in enumerate(VIEWS):
        ix=views==v
        right=tuple(z[ix] for z in goal[1:])
        result[view]={}
        for name,block in [('raw',base),('matched',new)]:
            assert np.array_equal(block[0],goal[0])
            zz=measure(g[block[0][ix]],tuple(z[ix] for z in block[1:]),right)
            assert zz['availability_change']==0
            if name=='raw':
                before=read(D/'shift.json')[view]['whole_shift']
                for key in ['common','common_wrong','cold_wrong','cold_mid','mid_shared','anchor_mae']:
                    assert np.isclose(before[key],zz[key])
            print(view,name,round(zz['common'],3),round(zz['common_wrong'],3),round(zz['cold_wrong'],3),
                  zz['mid_shared'],zz['cold_mid'],round(zz['anchor_mae'],3),flush=True)
            result[view][name]=zz
        r,t=result[view]['raw'],result[view]['matched']
        result[view]['closer']=bool(t['common_wrong']>r['common_wrong'] and t['cold_wrong']>r['cold_wrong']
             and t['mid_shared']>r['mid_shared'] and t['anchor_mae']<r['anchor_mae'])
    return record(path,result)

def verify():
    g,f,tr,b,h=design()
    for r in range(4):
        dest=folder(r)
        z=np.load(dest/'fit.npz')
        assert z['digest']==sha(dest/'fit.txt')
        assert (b[z['train']]==r).all() and np.array_equal(z['hold'],tr[b[tr]!=r])
        digest=sha(dest/'calibration.npz')
        for j in range(8):
            if j//2==r:continue
            active=[]
            for v in VIEWS:
                hist=np.load(dest/f'{v}{j}.npz')['bank']
                allowed=(f[hist]==0)|(b[hist]==r)|(h[hist]==j)
                assert allowed.all() and not (h[hist]==(j^1)).any()
                stage=np.load(dest/f'train{v}{j}.npz')
                assert stage['panel']==digest
                q,k,p=stage['q'],stage['k'],stage['p']
                assert np.array_equal(q,tr[h[tr]==j]) and (np.diff(np.sort(p),1)>0).all()
                assert np.array_equal(np.isin(p,g[hist]),k)
                active.append(np.intersect1d(q,hist))
            assert np.array_equal(np.sort(np.concatenate(active)),q)
    # Test the nine bridge marks against their established GPU implementation.
    meta=np.load(R/'v332_family/local.npz')['meta'][:N]
    for v in VIEWS:
        z=np.load(R/f'linked_memory/train_{v}.npz')
        sample=np.arange(0,len(z['keys']),127)
        keys=z['keys'][sample]
        q,ref=keys//N,keys%N
        old=z['x'][sample,...,:9]
        new=marks(v,q,ref[:,None],meta)[:,0]
        np.testing.assert_allclose(new,old,atol=1.e-3,rtol=.002)
    print('verified 4 catalog judges, 48 cross-fit banks, both mark implementations',flush=True)

def run():
    verify()
    dr=drift()
    text=Inputs()
    for i in range(4):
        fit(i,text,'nested',training(i)[1])
    for label in ['race','link']:
        key='scope_nested_'+label
        path=D/(key+'.json')
        if path.exists():continue
        result=contest(label,['original','nested'],key,CMD)
        print(label,result['intervals']['nested']['original'],flush=True)
        record(path,result)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

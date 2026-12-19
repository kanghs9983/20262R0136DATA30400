"""End-to-end comparison. Intervene only on the cold conditional density
before clearing the joint reader market. Use the same v571 decisions after it.
"""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from inventory_transfer import prepare,repair,blocks,T
from export_v571 import block,J,H
from outside_pressure import clear
from full_shift import shifts
from conditional_frontier import snapshot
from fusion_benchmark import prior
from prefix_challenge import witnesses
from v522_benchmark import VIEWS,OUT,ROOT,LOCAL,champion,record,ranks,difference
KEY='v586_buyer'
CMD='python inventory_transfer.py && python inventory_decisions.py'

def run():
    if (OUT/(KEY+'.json')).exists():return
    ids,g,a,old=champion()
    p,k=blocks(False)
    z=np.load(J/'held.npz')
    y=prepare()
    assert np.array_equal(y['p'],p) and np.array_equal(z['p'],p)
    start=time.perf_counter()
    n=repair(z['score'],y['x'],k)
    pred,detail=apply_market(ids,g,a,old,p,z,n)
    record(KEY,pred,CMD,'Occupancy-corrected joint reader market with the full v571 decision chain',
           dict(seconds=time.perf_counter()-start,scope='cached v585, global clearing and full v571 allocation'),detail)

def apply_market(ids,g,a,old,p,z,n):
    heads=witnesses()
    pred={};detail={}
    for j,v in enumerate(VIEWS):
        sl=slice(4000*j,4000*(j+1))
        part,s,_,(_,_,delta)=shifts(v)
        assert np.array_equal(part,p[sl])
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        h=prior(v,ids)
        ref=np.load(H/f'held_{v}.npz')
        assert np.array_equal(ref['p'],part)
        raw=ref['logits'][:,:,1]
        w=np.load(OUT/f'v485_joint_market_{v}.npz')['w']
        cost,_=clear(part,n[sl],w)
        post=n[sl]*w[0]-w[1]-cost
        simple=np.load(ROOT/f'v542_ratio/extension_{v}.npz')['post']
        f=snapshot(v)
        baseline=np.load(OUT/'v571_compatible.npz')[v]
        items,direct,reader=(heads[t][sl] for t in ('p','semantic','reader'))
        assert np.array_equal(items,np.take_along_axis(part,z['idx'][sl],1))
        results=[]
        for i in range(0,len(s),384):
            b=slice(i,i+384)
            result=block(a[v][b],old[v][b],known,{u:f[u][b] for u in ('p','low','ok','i')},
                         part[b],s[b],delta[b],tuple(x[b] for x in h),items[b],raw[b],simple[b],
                         post[b],direct[b],reader[b])
            results.append(result['v571_compatible'])
        pred[v]=np.vstack(results)
        detail[v]=dict(vs571=difference(ranks(pred[v],g),ranks(baseline,g)),
                       changed=int((np.sort(pred[v],1)!=np.sort(baseline,1)).any(1).sum()))
        print(v,detail[v],flush=True)
    return pred,detail

if __name__=='__main__':
    with threadpool_limits(3):run()

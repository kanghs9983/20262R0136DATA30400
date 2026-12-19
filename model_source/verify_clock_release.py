"""Before export require exact replay of both policies on every paired row."""
import time,json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from fusion_benchmark import DIR,ROOT,LOCAL,VEC,prior,baseline
from exchange_benchmark import current,OUT as EX,VIEWS,N,DEV
from robust_trade import OUT as TRACE
from transport_policy import weights
from transport_final_policy import run_batch,NAMES
from decoy_reference import paired,calibrate
from outside_pressure import market
from conditional_era import D,lookup,clocks
from choice_fusion import sources,merge,design

DEST=ROOT/'v376_official'
def select(obj,ix):return {k:x[ix] for k,x in obj.items()}
def replay(v,n,market_trial=None):
    ids,g,champ=current()
    w=weights()
    fold=np.load(ROOT/'v235_cold_expansion/conditional.npz')['fold']
    fixed=baseline()[v]
    known=np.load(LOCAL/'witness.npz')[v+'_reference']
    c=dict(np.load(ROOT/f'v240_cold_capacity/{v}.npz'))
    assert np.array_equal(ids,c['qids'])
    signals=np.load(ROOT/'v251_conditional_blocks/neural.npz')[v]
    dense=np.load(VEC/'vectors4.npz')['rank'][DEV:]
    heads=prior(v,ids)
    source=sources(False,v)
    p=merge(source)
    s=design(source,p)@np.load(EX/'weights.npz')['beta']
    q,u,cost,total=market(v)
    assert np.array_equal(p,q)
    np.testing.assert_allclose(s,u,atol=1e-6)
    bank=paired(False,v)
    curves=calibrate(v)
    both=np.load(ROOT/f'v332_family/both_{v}.npz')
    assert np.array_equal(both['p'][:,42:95],c['items'])
    peer=both['inc'][:,:,42:95]
    raw=np.load(DIR/'support/scores.npz')
    orig=np.load(DIR/'panel.npz')
    sl=slice(53*n,53*n+53)
    pool=np.column_stack([orig['pool'][N+DEV:],raw['pool'][:,sl]])
    data=dict(pool=pool,pos=np.concatenate([orig['positions'][N+DEV:],raw['positions'][:,sl]],1))
    for key in ['late','control']:
        d=np.load(DIR/'depth'/f'{key}.npz')
        data[key+'64']=np.column_stack([np.load(DIR/f'{key}.npz')['score'][DEV:],raw[key][:,sl]])
        data[key+'112']=np.column_stack([d['score'][DEV:,:64],d['extra'][:,sl]])
    a,b=clocks(pool,N+DEV+np.arange(len(pool)))
    z=np.load(D/'store_pair.npz')
    shift=(z['on']-z['off'])[DEV:]
    # v376 uses the exact floating point score when present, zero otherwise.
    seen=np.nan_to_num(lookup(pool[:,64:],z['pool'][DEV:],shift))
    ext=np.load(TRACE/'complete.npz')['inc'][:,sl]
    wt=np.load(TRACE/'conditional.npz')['theta']
    x=a*wt[0]+b*wt[1]
    changes=dict(simple=a*np.load(D/'era_rank.npz')['w'][DEV:,None],finish=x[:,64:]+seen*wt[2],
                 complete=x+np.column_stack([shift[:,:64],ext])*wt[2])
    refs={key:np.load(EX/(key+'.npz'))[v] for key in ('v324_complete','v344_replay','v358_format',*NAMES)}
    refs['joint_early']=np.load(TRACE/'joint_early.npz')[v]
    tested=0
    for k in range(4):
        z=np.load(ROOT/f'v241_cold_uncertainty/fold{k}.npz')
        theta=[z[j] for j in ('mu','sd','beta','cov')]
        ix=np.flatnonzero(fold==k)
        for start in range(0,len(ix),384):
            j=ix[start:start+384]
            args=(select(c,j),theta,signals[j],dense[j],fixed[j],champ[v][j],
                tuple(h[j] for h in heads),(p[j],s[j],cost[j],total),peer[:,j],known,select(data,j),w,
                select(changes,j),(*[x[j] for x in bank[:3]],known),curves)
            batch=run_batch(*args)
            for key,y in batch.items():
                bad=int((y!=refs[key][j]).any(1).sum())
                assert not bad,(v,key,k,bad)
            if market_trial is not None:market_trial(j,args)
            tested+=len(j)
    assert tested==4000
    print('verified',v,tested,flush=True)
    return {key:int((refs[key]==g[:,None]).any(1).sum()) for key in NAMES}

if __name__=='__main__':
    with threadpool_limits(3):
        DEST.mkdir(exist_ok=True)
        data={v:replay(v,n) for n,v in enumerate(VIEWS)}
        print(data)
        (DEST/'verified.json').write_text(json.dumps(data,indent=2))

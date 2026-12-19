"""Do not use these answer-dependent quantities in rankers or deployment."""
from pathlib import Path
import numpy as np
from ownership_joint import JOINT,REPORT,threadpool_limits
from support_result import V,ROUTES,slate,sha,design,read,record,TARGET
from token_links import base
from whole_route import source

def audit():
    z=np.load(JOINT)
    assert sha(JOINT)==read(REPORT)['sha']
    g,f,tr,b,h=design()
    q=z['q']
    assert np.array_equal(q,np.tile(tr,2))
    hit={}
    results={'source':sha(JOINT)}
    for n in ROUTES:
        a=np.load(slate(n))
        p,k=a['p'],a['k']
        result=np.load(base.dest(n))
        assert np.array_equal(q,a['q']) and np.array_equal(q,result['q'])
        known=np.zeros(len(q),bool)
        for v,ix in zip(V,np.split(np.arange(len(q)),2)):
            for u in range(8):
                rs=ix[h[q[ix]]==u]
                bank=g[np.load(source(v,u))['bank']]
                known[rs]=np.isin(g[q[rs]],bank)
                assert np.array_equal(k[rs],np.isin(p[rs],bank))
        assert (known.reshape(2,-1).sum(0)==1).all()
        y=g[q,None]
        t=p==y
        warm=(z[n+'_warm'][-1]==y)
        cold=(z[n+'_cold']==y)
        sizes=z[n+'_count'][-1]
        pred=z[n+'_pred'][-1]
        ok=(pred==y).any(1)
        primary=t.any(1)
        extra=(np.load(TARGET)['proposed']==y).any(1)
        assert not ok[~(primary|extra)].any()
        assert not (warm.any(1)&~known).any() and not (cold.any(1)&known).any()
        post=result['values'][0]
        s=post[np.arange(len(q)),t.argmax(1)]
        cr=np.where(primary,1+((~k)&(post>s[:,None])).sum(1),301)
        assert np.array_equal(cr[~known]<=10,cold.any(1)[~known])
        hit[n]=ok
        detail={}
        for v,ix in zip(V,np.split(np.arange(len(q)),2)):
            def count(x):return int(x[ix].sum())
            miss=~ok
            d={'hits':count(ok),'missing':count(~(primary|extra))}
            for label,mask,sl,cap in [('known',known,sizes,warm),('cold',~known,10-sizes,cold)]:
                m=mask&miss
                d[label]=dict(n=count(mask),miss=count(m),absent=count(m&~(primary|extra)),
                              pure_seat_ceiling=count(m&cap.any(1)),no_seat=count(m&(sl==0)),
                              last_at_risk=count(mask&ok&(sl==1+cap.argmax(1))))
            m=~known&miss&(sizes<10)
            d['cold_reorder_only']=np.histogram(cr[ix][m[ix]],[1,11,21,51,101,301,302])[0].tolist()
            d['known_rescue_pool']=count(miss&known&~warm.any(1)&(primary|extra)&(sizes>0))
            print(n,v,d,flush=True)
            detail[v]=d
        results[n]=detail
    common=~hit['race']&~hit['link']
    print('both miss when cold and when warm',common.reshape(2,-1).all(0).sum())
    results['both_roles_both_lists']=int(common.reshape(2,-1).all(0).sum())
    out=JOINT.parent/'structure.json'
    if out.exists():assert read(out)==results
    else:record(out,results)
if __name__=='__main__':
    with threadpool_limits(2):audit()

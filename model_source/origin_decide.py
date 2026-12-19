"""Transport the conditional likelihood ratio, not a second full reader.
An unchanged query has exactly the same normalizer and occupant list.
No choice of location, weight, clipping threshold or intercept on outer data."""
import sys,time
import numpy as np
from scipy.special import logsumexp
import citation_route as parent
from origin_fit import (D,INDEX,bank,sha,design_matrix,model,source,design,read,out,
                        save,commit,ROUTES,threadpool_limits)
from support_result import evaluate,choose,slate

NAMES=['combined','duel','duel_tail','other_buyers','shuffled_origin','real_origin']
ARMS=['shuffled','real']
REPORT=D/'origin_result.json'
CMD='python citation_origin.py && python citation_test.py && python origin_fit.py && python origin_decide.py'
def dest(n):return D/f'origin_{n}.npz'
def proof(n):return [sha(parent.dest(n)),sha(out(n)),*[sha(model(i)) for i in range(4)]]
def check(i,t):
    a=np.load(model(i))
    assert a['source']==sha(source(i))
    # Both models are fit together, charge the joint fit once.
    return dict(fit=float(a['seconds']) if t==ARMS[0] else 0.,peak=0.,
                prepare=float(np.load(source(i))['seconds']))

def ratio(x,coef,k):
    # Conditional odds for a candidate with versus without the mention
    # origin. The common score has already contributed to the final graph.
    z=x@coef.T
    z[k]=-np.inf
    z=z-logsumexp(z,axis=1,keepdims=True)
    z[k]=0.
    return np.diff(z,axis=2).transpose(2,0,1)

def run(verify):
    g,_,tr,b,_=design()
    for n in ROUTES:
        parentfile=parent.dest(n)
        assert sha(parentfile)==read(parent.REPORT)[n]['sha']
        parent_data=np.load(parentfile)
        assert parent_data['proof'].tolist()==parent.proof(n)
        pool=np.load(slate(n))
        a=np.load(out(n))
        assert a['proof'].tolist()==bank(n)
        q,p,k=pool['q'],pool['p'],pool['k']
        assert np.array_equal(q,np.tile(tr,2)) and np.array_equal(q,a['q']) and np.array_equal(q,parent_data['q'])
        tick=time.perf_counter()
        s,x=a['s'],a['x']
        y=np.full((2,*p.shape),np.nan,'f')
        for i in range(4):
            rows=np.flatnonzero(b[q]==i)
            r=np.load(source(i))
            assert not np.intersect1d(g[r['q']],g[q[rows]]).size
            assert r['proof'].tolist()==bank(i)
            coef=np.load(model(i))['coef']
            z=design_matrix(s[rows],x[rows])
            effect=ratio(z,coef,k[rows])
            np.testing.assert_allclose(effect[:,:1],ratio(z[:1],coef,k[rows][:1]),atol=.00001,rtol=0)
            np.testing.assert_allclose(ratio(z[:3],np.repeat(coef[:1],3,axis=0),k[rows][:3]),0.,atol=1.e-7)
            y[:,rows]=effect
        assert not y[:,k].any() and np.isfinite(y).all()
        vals=parent_data['values'][[0,1,2,4]]
        final=np.concatenate([vals,vals[-1]+y])
        active=parent_data['active']
        pred=parent_data['pred'][[0,1,2,4]]
        top=np.stack([choose(p,k,z,pred[0],active) for z in final])
        assert np.array_equal(top[:4],pred) and (top[:,active]==pred[0,active]).all()
        if dest(n).exists():
            old=np.load(dest(n))
            assert np.array_equal(top,old['pred']) and np.array_equal(final,old['values'])
            assert old['proof'].tolist()==proof(n)
        else:
            assert not verify
            save(dest(n),q=q,pred=top,values=final,active=active,names=NAMES,proof=proof(n),
                 seconds=float(a['seconds'])+time.perf_counter()-tick,peak=a['peak'],commit=commit())
        print(n,'frozen',len(q),flush=True)
if __name__=='__main__':
    with threadpool_limits(2):
        verify='--verify' in sys.argv
        run(verify)
        evaluate(verify,dest=dest,proof=proof,names=NAMES,arms=ARMS,check=check,
                 cache=INDEX,output=REPORT,command=CMD,prefix='voice_origin_')

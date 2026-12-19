"""Can an independent continuation be carried through the clean duel?
The lexical duel already has a graph. Transfer only the intervention
inside a *single* graph, not a second copy of prefix competition.
No label, training, query exchange, blending coefficient or archive prior."""
import sys,time
import numpy as np
import continuation_route as parent
from support_result import (choose,evaluate,read,slate,ROUTES,sha,threadpool_limits)
from continuation_fit import check,CACHE,D,ARMS
from deep_train import commit,save

NAMES=['combined','duel','only_tail','duel_tail']
REPORT=D/'duel.json'
CMD=parent.CMD+' && python continuation_duel.py'
def dest(n):return D/f'duel_{n}.npz'
def proof(n):return [sha(parent.dest(n)),sha(CACHE),sha(slate(n))]

def freeze(verify):
    fields=np.load(CACHE)
    empty=np.tile(fields['count'].sum(1)==0,2)
    for n in ROUTES:
        t=time.perf_counter()
        base=np.load(parent.dest(n))
        assert base['proof'].tolist()==parent.proof(n)
        assert sha(parent.dest(n))==read(parent.REPORT)[n]['sha']
        assert base['names'].tolist()==parent.NAMES
        z=np.load(slate(n))
        q,p,k=z['q'],z['p'],z['k']
        assert np.array_equal(q,np.tile(fields['q'],2)) and np.array_equal(q,base['q'])
        cold=~base['active']
        keep=base['pred'][0]
        v=base['values']
        delta=v[-1]-v[-2]
        assert np.max(np.abs(delta[empty]))<=1.e-5 and not delta[k].any()
        delta[empty]=0.
        out=np.concatenate([v[:2],v[:2]+delta])
        top=np.stack([choose(p,k,w,keep,~cold) for w in out])
        assert np.array_equal(top[:2],base['pred'][:2])
        assert np.array_equal(top[:2,empty],top[2:,empty])
        assert (top[:,~cold]==keep[~cold]).all()
        if dest(n).exists():
            a=np.load(dest(n))
            assert a['proof'].tolist()==proof(n)
            assert np.array_equal(a['pred'],top) and np.array_equal(a['values'],out)
        else:
            assert not verify
            save(dest(n),q=q,active=~cold,names=NAMES,values=out,pred=top,proof=proof(n),
                 commit=commit(),seconds=float(base['seconds'])+time.perf_counter()-t,peak=base['peak'])
        print('locked',n,len(q),flush=True)

if __name__=='__main__':
    with threadpool_limits(2):
        verify='--verify' in sys.argv
        freeze(verify)
        evaluate(verify,dest=dest,proof=proof,names=NAMES,arms=ARMS,check=check,
                 cache=CACHE,output=REPORT,command=CMD,prefix='continuation_duel_')

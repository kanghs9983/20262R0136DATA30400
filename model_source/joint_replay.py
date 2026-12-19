"""Intervene at the actual input to the frozen, nested lexical duel.
Run either the new read or just its projection on the isolated reads.
No additional fitting, archived scores, posterior blending or rule search."""
import sys,time
import numpy as np
import torch
import duel_relay_route as graph
from joint_screen import D,CACHE,sha,duel,proof as lineage,read,save,design,commit,threadpool_limits
from support_result import evaluate,choose,ROUTES,reference
from graph_tournament import take,key

NAMES=['combined','duel','duel_tail','projected_tail','linked_tail']
RESULT=D/'replay.json'
CMD='python joint_read.py && python joint_screen.py && python joint_replay.py'
def dest(n):return D/f'fixed_{n}.npz'
def proof(n):
    return [sha(CACHE),sha(duel.dest(n)),sha(reference(n)),*[sha(graph.receipt(i)) for i in range(4)]]

def intervene(x,delta):
    # Replace the two absolute similarities, and recompute their original
    # posterior margins. Do not change availability, topic edges or tokens.
    s,live,h,*rest=x
    w=s.masked_fill(~live,-1.e5).softmax(1)*live
    h=h.clone()
    h[...,:2]+=delta
    c=(h[...,:2]*w[:,:,None,None]).sum(1,keepdim=True)
    h[...,8:10]=(h[...,:2]-c).masked_fill(~live[:,:,None,None],0)
    return s,live,h,*rest

@torch.inference_mode()
def replay(verify):
    d=np.load(CACHE)
    assert d['proof'].tolist()==lineage()
    g,_,tr,b,_=design()
    rd=graph.Hybrid()
    assert np.array_equal(d['keys'],rd.base.keys)
    delta=d['x']
    fit=[graph.checked(i)['q'] for i in range(4)]
    for name,q,p,k,s,_ in graph.routes():
        base=np.load(duel.dest(name))
        assert read(duel.REPORT)[name]['sha']==sha(duel.dest(name))
        assert base['proof'].tolist()==duel.proof(name)
        assert np.array_equal(q,np.tile(tr,2)) and np.array_equal(base['q'],q)
        if dest(name).exists():
            saved=np.load(dest(name))
            assert saved['proof'].tolist()==proof(name)
            if not verify:continue
        else:assert not verify
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        vals=base['values']
        final=np.concatenate([vals[[0,1,-1]],np.full((2,*p.shape),np.nan,'f')])
        for i in range(4):
            ids=np.flatnonzero(b[q]==i)
            assert not np.intersect1d(g[q[ids]],g[fit[i]]).size
            net=graph.restore(i,'duel')
            if verify:ids=np.concatenate([np.r_[v[:16],v[-16:]] for v in np.split(ids,2)])
            for j in range(0,len(ids),48):
                sl=ids[j:j+48]
                x=take(rd.panel(q[sl],p[sl],k[sl],s[sl]),'graph_mlp')
                zero=net(*x,'graph_mlp')
                torch.testing.assert_close(zero,torch.as_tensor(vals[1,sl],device='cuda'),rtol=1.e-4,atol=1.e-4)
                live=~k[sl]
                idx=np.searchsorted(rd.base.keys,key(q[sl],p[sl])[live])
                a=torch.zeros((*live.shape,2,5,2),device='cuda')
                a[x[1]]=torch.as_tensor(delta[idx],device='cuda')
                if not j:
                    y=intervene(x,torch.zeros_like(a[:,:,0]))
                    torch.testing.assert_close(y[2],x[2],rtol=0,atol=2.e-6)
                for m,f in enumerate((a[:,:,0]-a[:,:,1],a[:,:,0])):
                    y=intervene(x,f)
                    out=net(*y,'graph_mlp')
                    if not j:
                        one=net(*(z[:1] for z in y),'graph_mlp')
                        torch.testing.assert_close(one,out[:1],rtol=.0001,atol=.0001)
                    final[3+m,sl]=out.cpu().numpy()+(vals[-1,sl]-vals[1,sl])
            if verify:np.testing.assert_allclose(final[:,ids],saved['values'][:,ids],atol=.0001,rtol=.0001)
            else:graph.pace()
        if verify:
            print(name,'replayed 256 lists',flush=True)
            continue
        assert np.isfinite(final).all() and (final[:,k]==vals[0,k]).all()
        mask=base['active']
        top=np.stack([choose(p,k,t,base['pred'][0],mask) for t in final])
        assert np.array_equal(top[:3],base['pred'][[0,1,-1]])
        save(dest(name),q=q,pred=top,values=final,active=mask,proof=proof(name),names=NAMES,
             seconds=time.perf_counter()-start,commit=commit(),
             peak=max(float(d['peak']),torch.cuda.max_memory_allocated()/2**20))
        print('frozen',name,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        verify='--verify' in sys.argv
        replay(verify)
        evaluate(verify,dest=dest,proof=proof,names=NAMES,arms=('isolated','linked'),check=None,
                 cache=CACHE,output=RESULT,command=CMD,prefix='joint_read_')

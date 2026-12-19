"""Counterfactual lexical channel. No refit, no change in nominations,
reference availability, continuation, market seats or document identities."""
import time,sys
import numpy as np
import torch
from citation_inputs import CACHE,D,LAW,sha,save,commit,threadpool_limits,lineage
from joint_replay import graph,take,key,duel,read,choose,evaluate,design,reference

REPORT=D/'results.json'
NAMES=['combined','duel','duel_tail','frequency_control','other_buyers']
CMD='python citation_law.py && python citation_inputs.py && python citation_route.py'
def dest(n):return D/f'lock_{n}.npz'
def proof(n):return [sha(CACHE),sha(duel.dest(n)),sha(reference(n)),*[sha(graph.receipt(i)) for i in range(4)]]

def transform(args,w,ids):
    s,live,h,ix,valid,attr,record=args
    out=h.clone()
    change=torch.zeros_like(h[:,:,:,:6])
    change[live]=w
    out[:,:,:,2:8]=change
    m=s.masked_fill(~live,-1.e5).softmax(1)*live
    avg=(change*m[:,:,None,None]).sum(1,keepdim=True)
    out[:,:,:,10:16]=(change-avg).masked_fill(~live[:,:,None,None],0.)
    r=record.clone()
    r[...,0][live]=ids
    return s,live,out,ix,valid,attr,r

@torch.inference_mode()
def score(verify):
    g,_,tr,b,_=design()
    laws=np.load(LAW)
    assert laws['proof'].tolist()==lineage()
    weights=laws['law']
    rd=graph.Hybrid()
    data=np.load(CACHE)
    assert sha(LAW)==data['law'] and np.array_equal(data['keys'],rd.base.keys)
    x=data['x']
    for j in range(0,len(x),30000):
        sl=slice(j,j+30000)
        np.testing.assert_allclose(x[sl,0],rd.base.x[sl,:,2:8],atol=2.e-5,rtol=2.e-5)
    train=[graph.checked(i)['q'] for i in range(4)]
    for name,q,p,k,s,_ in graph.routes():
        base=np.load(duel.dest(name))
        assert np.array_equal(q,base['q']) and np.array_equal(q,np.tile(tr,2))
        assert sha(duel.dest(name))==read(duel.REPORT)[name]['sha']
        assert base['proof'].tolist()==duel.proof(name)
        if dest(name).exists():
            saved=np.load(dest(name))
            assert saved['proof'].tolist()==proof(name)
            if not verify:continue
        else:assert not verify
        torch.cuda.reset_peak_memory_stats()
        tic=time.perf_counter()
        values=base['values'][[0,1,-1]]
        alt=np.full((2,*p.shape),np.nan,'f')
        for i in range(4):
            rows=np.flatnonzero(b[q]==i)
            assert not np.intersect1d(g[q[rows]],g[train[i]]).size
            if verify:rows=np.concatenate([np.r_[r[:16],r[-16:]] for r in np.split(rows,2)])
            net=graph.restore(i,'duel')
            for j in range(0,len(rows),64):
                sl=rows[j:j+64]
                args=take(rd.panel(q[sl],p[sl],k[sl],s[sl]),'graph_mlp')
                idx=np.searchsorted(rd.base.keys,key(q[sl],p[sl])[~k[sl]])
                features=torch.tensor(x[idx],device='cuda')
                ids=torch.tensor(weights[:,rd.terms[idx]],device='cuda')
                for m in (0,1,2):
                    new=transform(args,features[:,m],ids[m])
                    pred=net(*new,'graph_mlp')
                    if m==0:
                        assert torch.equal(new[-1],args[-1])
                        torch.testing.assert_close(new[2],args[2],rtol=2.e-5,atol=2.e-5)
                        torch.testing.assert_close(pred,torch.as_tensor(values[1,sl],device='cuda'),atol=.0001,rtol=.0001)
                    else:
                        alt[m-1,sl]=pred.cpu().numpy()+(values[2,sl]-values[1,sl])
                        if j==0:
                            torch.testing.assert_close(net(*(z[:1] for z in new),'graph_mlp'),pred[:1],rtol=.0001,atol=.0001)
            if verify:np.testing.assert_allclose(alt[:,rows],saved['values'][3:,rows],atol=.0001,rtol=.0001)
            else:graph.pace()
        if verify:
            print('replayed',name,256,flush=True)
            continue
        scores=np.concatenate([values,alt])
        assert np.isfinite(scores).all() and (scores[:,k]==s[k]).all()
        active=base['active']
        top=np.stack([choose(p,k,t,base['pred'][0],active) for t in scores])
        assert np.array_equal(top[:3],base['pred'][[0,1,-1]])
        save(dest(name),proof=proof(name),values=scores,names=NAMES,q=q,active=active,pred=top,
             seconds=time.perf_counter()-tic,peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
        print('locked',name,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        verify='--verify' in sys.argv
        score(verify)
        evaluate(verify,dest=dest,proof=proof,names=NAMES,arms=('control','observed'),check=None,
                 cache=CACHE,output=REPORT,command=CMD,prefix='outside_voice_')

"""Lock both independent and joint re-fits before releasing top-ten outcomes."""
import time,sys
import torch
import numpy as np
from support_fit import (Field,Certificate,model,audit,ARMS,checked,sha,D,design,
                         commit,save,threadpool_limits,pace)
from binding_graph_route import reference,upstream,choose,routes,take

NAMES=['combined','duel','independent','dependency_removed','joint']
def dest(n):return D/f'locked_{n}.npz'
def proof(n):
    return [sha(reference(n)),*[sha(audit(i,t)) for i in range(4) for t in ARMS]]
def load(i,tag):
    params=torch.load(model(i,tag),map_location='cpu',weights_only=True)
    net=Certificate(params['mu'],params['std'],tag=='joint')
    net.load_state_dict(params)
    return net.eval().cuda()

@torch.inference_mode()
def calculate(nets,x,check):
    null=nets[0].modes(*x)[0]
    disabled,full=nets[1].modes(*x)
    scores=torch.stack([null,disabled,full])
    assert scores.isfinite().all() and (scores[:,~x[1]]==x[0][~x[1]]).all()
    if check:
        one=tuple(z[:1].clone() for z in x)
        torch.testing.assert_close(scores[:,:1],calculate(nets,one,False),atol=1.e-4,rtol=1.e-4)
        one[-1][:,:,1]=one[-1][:,:,0]
        switch=calculate(nets,one,False)
        torch.testing.assert_close(switch[0],scores[0,:1],atol=1.e-4,rtol=1.e-4)
        torch.testing.assert_close(switch[1],switch[2],atol=1.e-6,rtol=0)
    return scores

def run(verify):
    train=[[checked(i,t)['q'] for t in ARMS] for i in range(4)]
    g,_,tr,b,_=design()
    rd=Field()
    for n,q,p,k,s,hist in routes():
        given=np.load(reference(n))
        assert given['proof'].tolist()==upstream(n)
        assert np.array_equal(q,np.tile(tr,2)) and np.array_equal(given['q'],q)
        file=dest(n)
        if file.exists():
            z=np.load(file)
            assert z['proof'].tolist()==proof(n)
            if not verify:continue
            stored=z['values'][2:]
        else:assert not verify
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        raw=np.full((3,len(p),p.shape[1]),np.nan,'f')
        for i in range(4):
            ids=np.flatnonzero(b[q]==i)
            assert not np.intersect1d(g[q[ids]],g[np.concatenate(train[i])]).size
            nets=[load(i,tag) for tag in ARMS]
            if verify:
                # Re-evaluate both reference conditions and both endpoints
                # of the sorted cohort. Selection is independent of outcomes.
                ids=np.concatenate([np.r_[r[:16],r[-16:]] for r in np.split(ids,2)])
            for j in range(0,len(ids),64):
                r=ids[j:j+64]
                panel=rd.panel(q[r],p[r],k[r],s[r])
                x=take(panel,'graph_mlp')
                raw[:,r]=calculate(nets,x,j==0).cpu().numpy()
            if verify:np.testing.assert_allclose(raw[:,ids],stored[:,ids],atol=.0001,rtol=.0001)
            else:pace()
        if verify:
            print('checked logits',n,4*64,flush=True)
            continue
        assert np.isfinite(raw).all()
        val=np.concatenate([given['values'][[0,-1]],raw])
        top=given['pred'][0]
        live=given['active']
        pred=np.stack([choose(p,k,score,top,live) for score in val])
        assert np.array_equal(pred[:2],given['pred'][[0,-1]])
        assert (pred[:,live]==top[live]).all()
        save(file,q=q,proof=proof(n),names=NAMES,values=val,pred=pred,active=live,
             seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
        print('locked',n,len(q),sha(file)[:12],flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--verify' in sys.argv)

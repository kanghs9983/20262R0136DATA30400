"""Score both nomination directions and the same-weight reversed intervention."""
import sys,time
import numpy as np
import torch
from anchor_fit import (D,ARMS,cp,check,log,Kernel,Geometry,threadpool_limits,save,
                        sha,commit,design,pace,CACHE)
from support_route import routes,reference,upstream,take,choose
from support_result import evaluate

NAMES=['combined','duel','anchor_to_candidate','reversed','candidate_to_anchor']
REPORT=D/'direction.json'
CMD='python support_neighborhood.py && python anchor_fit.py && python anchor_route.py'
def dest(n):return D/f'anchor_{n}.npz'
def proof(n):return [sha(reference(n)),*[sha(log(i,t)) for i in range(4) for t in ARMS]]
def load(i,tag):
    a=torch.load(cp(i,tag),weights_only=True,map_location='cpu')
    net=Kernel(a['mu'],a['std'],ARMS[tag])
    net.load_state_dict(a)
    return net.eval().cuda()

def calculate(nets,x,verify):
    normal=nets[0](*x,'graph_mlp')
    treatment=nets[1](*x,'graph_mlp')
    flip=x[-1].clone()
    flip[...,5:7]=flip[...,5:7].flip(-1)
    reversed_score=nets[1](*x[:-1],flip,'graph_mlp')
    z=torch.stack([normal,reversed_score,treatment])
    assert torch.isfinite(z).all() and (z[:,~x[1]]==x[0][~x[1]]).all()
    if verify:
        one=tuple(v[:1] for v in x)
        torch.testing.assert_close(z[:,:1],calculate(nets,one,False),rtol=.0001,atol=.0001)
        # If all relations are reciprocal in rank, switching directions
        # under the same weights must leave the entire output unchanged.
        dup=one[-1].clone()
        dup[...,6]=dup[...,5]
        alt=calculate(nets,(*one[:-1],dup),False)
        torch.testing.assert_close(alt[1],alt[2],rtol=0,atol=1e-6)
    return z

@torch.no_grad()
def score(verify,*,check=check,arms=ARMS,geometry=Geometry,dest=dest,load=load,
          calculate=calculate,proof=proof,names=NAMES):
    train=[[check(i,t)['q'] for t in arms] for i in range(4)]
    g,_,tr,b,_=design()
    rd=geometry()
    for n,q,p,k,s,_ in routes():
        base=np.load(reference(n))
        assert base['proof'].tolist()==upstream(n) and np.array_equal(q,base['q'])
        assert np.array_equal(q,np.tile(tr,2))
        file=dest(n)
        if file.exists():
            a=np.load(file)
            assert a['proof'].tolist()==proof(n)
            if not verify:continue
            stored=a['values'][2:]
        else:assert not verify
        torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        raw=np.full((len(names)-2,*p.shape),np.nan,'f')
        for i in range(4):
            rows=np.flatnonzero(b[q]==i)
            assert not np.intersect1d(g[q[rows]],g[np.concatenate(train[i])]).size
            nets=[load(i,tag) for tag in arms]
            if verify:rows=np.concatenate([np.r_[r[:16],r[-16:]] for r in np.split(rows,2)])
            for j in range(0,len(rows),64):
                r=rows[j:j+64]
                x=take(rd.panel(q[r],p[r],k[r],s[r]),'graph_mlp')
                raw[:,r]=calculate(nets,x,j==0).cpu().numpy()
            if verify:np.testing.assert_allclose(raw[:,rows],stored[:,rows],rtol=.0001,atol=.0001)
            else:pace()
        if verify:
            print(n,'replayed 256 lists',flush=True)
            continue
        assert np.isfinite(raw).all()
        val=np.concatenate([base['values'][[0,-1]],raw])
        seats=base['active']
        top=np.stack([choose(p,k,z,base['pred'][0],seats) for z in val])
        assert np.array_equal(top[:2],base['pred'][[0,-1]])
        assert (top[:,seats]==top[0,seats]).all()
        save(file,pred=top,q=q,names=names,values=val,active=seats,proof=proof(n),
             seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
        print('locked',n,len(q),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        verify='--verify' in sys.argv
        score(verify)
        evaluate(verify,dest=dest,proof=proof,names=NAMES,arms=ARMS,check=check,
                 cache=CACHE,output=REPORT,command=CMD,prefix='anchor_kernel_')

"""Compare complete and projected graphs. Remove the residual from the
complete weights too. Pre-existing scores and reference seats are fixed."""
import sys
import torch
from continuation_fit import (Panel,Joint,cp,log,check,ARMS,threadpool_limits,D,CACHE,sha)
from anchor_route import score,reference,evaluate

NAMES=['combined','duel','projected','removed','observed']
REPORT=D/'outcome.json'
MAX_DIFF=0.
CMD=' && '.join('python continuation_'+x+'.py' for x in ('embed','fields','probe','fit','route'))
def dest(n):return D/f'locked_{n}.npz'
def proof(n):return [sha(reference(n)),*[sha(log(i,t)) for i in range(4) for t in ARMS]]
def load(i,tag):
    a=torch.load(cp(i,tag),map_location='cpu',weights_only=True)
    assert len(a['mu'])==32
    net=Joint(a['mu'][:-14],a['std'][:-14],ARMS[tag])
    net.load_state_dict(a)
    return net.eval().cuda()

def calculate(nets,x,verify):
    global MAX_DIFF
    f=x[-1]
    ablate=f.clone()
    ablate[...,10:]=0.
    projected=nets[0](*x,'graph_mlp')
    removed=nets[1](*x[:-1],ablate,'graph_mlp')
    observed=nets[1](*x,'graph_mlp')
    z=torch.stack([projected,removed,observed])
    assert torch.isfinite(z).all() and (z[:,~x[1]]==x[0][~x[1]]).all()
    empty=~f[...,0].bool().flatten(1).any(1)
    assert torch.equal(f[empty],ablate[empty])
    # Compare the two independent CUDA scatter reductions, retaining
    # their actual predictions. Final top tens must still match exactly.
    if empty.any():
        MAX_DIFF=max(MAX_DIFF,float((removed[empty]-observed[empty]).abs().max()))
        torch.testing.assert_close(removed[empty],observed[empty],rtol=0,atol=1.e-5)
    if verify:
        torch.testing.assert_close(projected,nets[0](*x[:-1],ablate,'graph_mlp'),rtol=0,atol=1.e-5)
        one=tuple(v[:1] for v in x)
        torch.testing.assert_close(z[:,:1],calculate(nets,one,False),rtol=.0001,atol=.0001)
        # Re-order reviews together on every endpoint of every edge.
        other=list(one)
        for j in (2,-1):other[j]=other[j].roll(2,2)
        torch.testing.assert_close(z[:,:1],calculate(nets,other,False),rtol=.0001,atol=.0001)
    return z

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        verify='--verify' in sys.argv
        score(verify,check=check,arms=ARMS,geometry=Panel,dest=dest,load=load,
              calculate=calculate,proof=proof,names=NAMES)
        print('max empty score difference',MAX_DIFF,flush=True)
        evaluate(verify,dest=dest,proof=proof,names=NAMES,arms=ARMS,check=check,
                 cache=CACHE,output=REPORT,command=CMD,prefix='continuation_')

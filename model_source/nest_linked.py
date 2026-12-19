"""Recover the reference-only intermediate logits without any life decoder."""
import itertools
import numpy as np
import torch
from nest_train import decode,ROOT,Link,design,sha,threadpool_limits,R,N
from scope_fit import WIDTH,train_inputs

def prepare():
    g,f,tr,b,h=design()
    torch.set_num_threads(2)
    meta=np.load(R/'v332_family/local.npz')['meta'][:N]
    for a,c in itertools.combinations(range(4),2):
        i,j=sorted(set(range(4))-{a,c})
        cp=ROOT/f'{a}{c}marks.pt'
        z=np.load(cp.with_suffix('.npz'))
        assert z['model']==sha(cp) and np.isin(b[z['q']],[a,c]).all()
        net=Link(False).cuda()
        net.load_state_dict(torch.load(cp,weights_only=True))
        for x,y in [(i,j),(j,i)]:
            decode(x,y,dict(marks=net.eval()),None,None,meta)
        print('omitted',i,j,flush=True)

def learn(i):
    g,f,tr,b,h=design()
    q,p,s,k=train_inputs(i)
    for j in range(4):
        if j==i:continue
        z=np.load(ROOT/f'memory{i}_learn{j}.npz')
        base=np.load(ROOT/f'outer{i}_learn{j}.npz')
        take=b[q]==j
        assert np.array_equal(z['q'],q[take]) and not np.intersect1d(g[tr[b[tr]==i]],g[q]).size
        assert np.array_equal(np.sort(z['p']),np.sort(base['p']))
        assert np.array_equal(np.sort(np.where(z['k'],z['p'],-1)),np.sort(np.where(base['k'],base['p'],-1)))
        p[take]=z['p'][:,:WIDTH];s[take]=z['prior'][:,:WIDTH];k[take]=z['k'][:,:WIDTH]
    return q,p,s,k

if __name__=='__main__':
    with threadpool_limits(2):prepare()

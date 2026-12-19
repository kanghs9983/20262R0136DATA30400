"""Score the second natural trajectory of every mirrored list with the
same out-of-sample checkpoint. Never substitute outer predictions for inputs."""
import time,subprocess
import numpy as np
import torch
from witness_mirror import (design,start,setup,check,FixedEffect,path,validate,NEST,
                            tensors,predict,save,sha,threadpool_limits,pace)
from nest_linked import learn
from bridge_embed import R

ROOT=R/'paired_graph'
ROOT.mkdir(exist_ok=True)

def dest(i,u):return ROOT/f'link_{i}_{u}.npz'

def source(i,u):
    return NEST/f'memory{i}_learn{u//2}.npz'

def parts():
    return [(i,u) for i in range(4) for u in range(8) if i!=u//2]

def verify_block(i,u,block):
    g,f,tr,b,h=design()
    fit,ev=validate(i,u,block)
    original=path(i,u)
    prev=np.load(original)
    cp=original.with_suffix('.pt')
    assert np.array_equal(prev['train'],fit) and np.array_equal(prev['q'],ev)
    assert prev['model']==sha(cp)
    assert prev['source']==sha(NEST/f'outer{i}_learn{u//2}.npz')
    donor=sorted(set(range(4))-{i,u//2})
    txt=NEST/(''.join(map(str,donor))+'marks.npz')
    mark=np.load(txt)
    assert mark['model']==sha(txt.with_suffix('.pt'))
    assert all(np.isin(b[mark[k]],donor).all() for k in ('train','q'))
    subset=tuple(v[h[block[0]]==u] for v in block)
    assert np.array_equal(subset[0],ev)
    assert not np.isin(g[tr[b[tr]==i]],g[np.r_[fit,ev]]).any()
    return subset,cp,[sha(original),sha(cp),sha(source(i,u)),sha(txt)]

def run():
    g,f,tr,b,h=design()
    x=None
    for i in range(4):
        block=learn(i)
        for j,u in parts():
            if i!=j:continue
            data,cp,proof=verify_block(i,u,block)
            out=dest(i,u)
            if out.exists():
                assert np.load(out)['proof'].tolist()==proof
                continue
            if x is None:
                x=start()
                setup(x)
            x.outer=i
            check(x,i,data)
            net=FixedEffect('sibling_map').cuda()
            net.load_state_dict(torch.load(cp,weights_only=True,map_location='cpu'))
            t=time.perf_counter()
            z=predict(net.eval(),x,tensors(data))
            secs=time.perf_counter()-t
            q,p,prior,k=data
            save(out,q=q,p=p,k=k,prior=prior,score=z,proof=proof,seconds=secs,
                 peak=torch.cuda.max_memory_allocated()/2**20,
                 commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
            assert np.array_equal(np.load(out)['score'],z)
            pace()
        print('outer',i,'link mirror inference complete',flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

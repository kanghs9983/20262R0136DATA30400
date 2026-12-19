"""Complete a random first block before extending. Never use outcomes to stop or pick rows."""
import sys,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
import torch,numpy as np
from torch.nn import functional as F
from leaf384_data import P,TOK,SEED,ROOT,FileLock,ROOTX,guard,pause,sha,save,commit,threadpool_limits
from leaf384_train import key,CK,setup,load,embed,batch,vectors

def source():
    return [sha(Path(__file__)),*key(),sha(CK)]

def cache(j):
    return ROOT/f'leaf384_part{j}.npz'

def blocks():
    z=np.load(P)
    order=np.random.default_rng(SEED).permutation(len(z['q']))
    p=z['p'];alive=z['alive']
    full=[]
    for rows in np.split(order,2):
        ids=np.unique(p[:,rows][alive[:,rows]])
        if full:ids=np.setdiff1d(ids,full[0][1])
        full.append((rows,ids))
    return full

@torch.inference_mode()
def run(check):
    torch.set_num_threads(2)
    sig=source()
    state=torch.load(CK,map_location='cpu',weights_only=True)
    assert state['sig']==key() and state['done']==192
    net=setup()
    load(net,state['state'])
    t=np.load(TOK)['tokens']
    center=torch.tensor(vectors('passage',50000),device='cuda').mean(0)
    sizes=np.count_nonzero(t,axis=1)
    for j,(q,ids) in enumerate(blocks()):
        path=cache(j)
        if path.exists():
            z=np.load(path)
            assert z['source'].tolist()==sig and np.array_equal(z['ids'],ids) and np.array_equal(z['rows'],q)
            if not check:continue
        elif check:
            assert j==1
            break
        else:
            guard()
        order=np.argsort(sizes[ids],kind='stable')
        if check:order=order[::-103].copy()
        tic=time.perf_counter()
        x=np.empty((len(ids),1024),'f')
        for a in range(0,len(order),16):
            if a%320==0:
                if not check:
                    now=datetime.now(timezone(timedelta(hours=9)))
                    if (now.hour,now.minute)>=(21,25) and j>0:
                        print('time gate, use complete first block only',flush=True)
                        return
                    guard()
                pause()
            if a%960==0:print('catalog block',j,a,len(order),int(sizes[ids[order[a]]]),round(time.perf_counter()-tic,1),flush=True)
            ix=order[a:a+16]
            x[ix]=F.normalize(embed(net,batch(t,ids[ix]),False)-center).cpu().numpy()
        if check:
            sim=(x[order]*z['x'][order]).sum(1)
            assert sim.min()>.9999
            print('verified',j,len(order),float(sim.min()),flush=True)
            continue
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),1.,atol=.0001)
        sec=time.perf_counter()-tic
        save(path,x=x,ids=ids,rows=q,source=sig,commit=commit(),seconds=sec,
             peak=torch.cuda.max_memory_allocated()/2**20)
        print('complete',j,len(ids),round(sec,2),flush=True)

if __name__=='__main__':
    with FileLock(str(ROOTX/'runner.lock'),timeout=400),threadpool_limits(2):run('--verify' in sys.argv)

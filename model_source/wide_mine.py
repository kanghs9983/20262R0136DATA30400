"""Generate natural 300-way training competitions with both inner and outer
products excluded from every decoder. Do not use final evaluation predictions."""
import time
import numpy as np
import torch
from wide_replay import (ROOT,design,threadpool_limits,pace,LIFE,Lifecycle,Link,features,forward,
                         tensor,fuse,sha,marks,VIEWS,save)
from bridge_mine import context,fields,folder,stem
from nest_panels import ROOT as THREE
from identity_control import verified

def path(i,j):return ROOT/f'nested{i}_{j}.npz'

def augment(i,part,view,ctx):
    root=folder(i)
    g,f,tr,b,h=design()
    a=np.load(root/f'{view}{part}.npz')
    c=np.load(root/f'full_{view}{part}.npz')
    z=np.load(root/f'train{view}{part}.npz')
    assert z['panel']==sha(root/'calibration.npz')
    q,p,k=z['q'],z['p'],z['k']
    assert (h[q]==part).all() and part//2!=i
    assert np.array_equal(a['q'],q) and np.array_equal(c['q'],q)
    idx=np.full(50000,-1,'i')
    bank=a['bank']
    assert not (b[bank]==i).any() and not (h[bank]==(part^1)).any()
    idx[g[bank]]=bank
    ref=idx[p]
    assert np.array_equal(k,ref>=0)
    # The source contains masked padding when 32 disjoint proposals do not
    # exist. Do not let a repeated padding key overwrite its real candidate.
    source=a['p']
    valid=a['valid']
    loc=np.empty_like(p)
    for t in range(0,len(q),32):
        sl=slice(t,t+32)
        m=np.full((len(q[sl]),50000),-1,'i2')
        u,v=np.where(valid[sl])
        m[u,source[sl][u,v]]=v
        loc[sl]=m[np.arange(len(m))[:,None],p[sl]]
    assert (loc>=0).all() and np.take_along_axis(valid,loc,axis=1).all()
    assert np.array_equal(p,np.take_along_axis(source,loc,axis=1))
    raw=c['raw'][np.arange(len(p))[:,None],loc]
    cold=np.take_along_axis(c['s'],loc,axis=1)
    assert np.array_equal(raw[:,:64],z['raw']) and np.array_equal(cold[:,:64],z['cold'])
    rv,edge=fields(q,p[:,64:],ref[:,64:],view,*ctx)
    return q,p,k,z['s'],cold,raw,np.concatenate([z['review'],rv],1),np.concatenate([z['edge'],edge],1),marks(view,q,ref,ctx[2])

@torch.inference_mode()
def run():
    verified()
    ctx=context()
    g,f,tr,b,h=design()
    a=np.load(LIFE/'fields.npz')
    assert np.array_equal(a['donor'],np.flatnonzero(f==0))
    style,event=tensor(a['x']),tensor(a['y'])
    for i in range(4):
        for j in range(4):
            if i==j or path(i,j).exists():continue
            t=time.perf_counter()
            anchor=THREE/f'outer{i}_learn{j}.npz'
            proof=np.load(anchor)
            folds=sorted(set(range(4))-{i,j})
            prefix=''.join(map(str,folds))
            checkpoint=stem(i,j)
            judge=np.load(checkpoint.with_suffix('.npz'))
            assert judge['digest']==sha(checkpoint.with_suffix('.txt'))
            assert np.isin(b[judge['train']],folds).all()
            nets={};hashes=[]
            for tag,net in [('marks',Link(False)),('age',Lifecycle(style.shape[1]))]:
                cp=THREE/f'{prefix}{tag}.pt'
                z=np.load(cp.with_suffix('.npz'))
                assert z['model']==sha(cp) and all(np.isin(b[z[k]],folds).all() for k in ['q','train'])
                net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
                nets[tag]=net.eval().cuda()
                hashes.append(sha(cp))
            blocks=[]
            for view in VIEWS:
                for part in (2*j,2*j+1):
                    q,p,k,s,cold,raw,rv,edge,m=augment(i,part,view,ctx)
                    idx=np.searchsorted(np.sort(proof['q'][:len(proof['q'])//2]),q)
                    half=np.split(np.arange(len(proof['q'])),2)[VIEWS.index(view)]
                    use=half[proof['q'][half].argsort()[idx]]
                    assert np.array_equal(proof['q'][use],q)
                    args=[tensor(q).long(),tensor(p).long(),*[tensor(v).float() for v in (s,cold,raw,rv,edge,m)]]
                    known=tensor(k)
                    out={}
                    for width in (64,300):
                        batches=[]
                        for n in range(0,len(p),48):
                            sl=slice(n,n+48)
                            u=features([a[sl] for a in args],width,known[sl,:width])
                            batches.append(torch.stack([forward(net,tag,u,style,event)[0] for tag,net in nets.items()]))
                        both=torch.cat(batches,1).cpu().numpy()
                        out[width]=fuse(both[0],both[1],k[:,:width])
                    head=proof['p'][use]
                    inv=p[:,:64].argsort(1)
                    take=np.take_along_axis(inv,head.argsort(1).argsort(1),axis=1)
                    assert np.array_equal(head,np.take_along_axis(p,take,axis=1))
                    np.testing.assert_allclose(np.take_along_axis(out[64],take,axis=1),
                                               proof['prior'][use],atol=.001,rtol=.0001)
                    # Match the frozen transfer rule exactly, including archived head scores.
                    out[64]=np.take_along_axis(proof['prior'][use],take.argsort(1),axis=1)
                    score=out[300].copy()
                    score[:,:64]=out[64]
                    for role in [False,True]:
                        w=k[:,:64]==role
                        delta=np.where(w,out[64]-out[300][:,:64],0).sum(1)/w.sum(1).clip(min=1)
                        score[:,64:]+=np.where(k[:,64:]==role,delta[:,None],0)
                    order=np.argsort(-score,axis=1,kind='stable')
                    blocks.append((use,q,*(np.take_along_axis(t,order,1) for t in (p,k,score))))
            u,q,p,k,s=[np.concatenate(cols) for cols in zip(*blocks)]
            pos=u.argsort()
            assert np.array_equal(u[pos],np.arange(len(q))) and np.array_equal(q[pos],proof['q'])
            assert (np.diff(np.sort(p,axis=1),axis=1)>0).all() and np.isfinite(s).all()
            save(path(i,j),q=q[pos],p=p[pos],s=s[pos],k=k[pos],models=hashes,anchor=sha(anchor),
                 seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20)
            print('outer / inner',i,j,len(q),round(time.perf_counter()-t,1),flush=True)
            pace()

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

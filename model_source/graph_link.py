"""Reconstruct the alternate 300 without the calendar. Use the same frozen
RACE neural heads and identity masks. Preserve the 64 logged scores exactly."""
import time,subprocess
import numpy as np
import torch
from wide_replay import (material,features,MEMORY,BASE,Link,forward,tensor,VIEWS,R,N,
                         verified,threadpool_limits,design,save,sha,pace)
from wide_choice import start,setup,score,FixedEffect
from graph_full_run import OLD,ROOT as PARENT,SOURCE as ORIGINAL

ROOT=PARENT/'linked'
ROOT.mkdir(exist_ok=True)
SOURCE=MEMORY/'slate_train.npz'
def dst(i):return ROOT/f'trunk{i}.npz'
def inputs(i):
    return [sha(p) for p in [SOURCE,ORIGINAL,MEMORY/f'marks{i}.pt',MEMORY/f'marks{i}.npz',
        OLD/f'sampled{i}.npz',OLD/f'sampled{i}.pt',BASE/'panel.npz']]

@torch.inference_mode()
def reconstruct(i,net,who,items,flags,prior,digest,meta,panel):
    result=np.full(items.shape,np.nan,'f')
    for v,idx in zip(VIEWS,np.split(np.arange(len(who)),2)):
        for j in [i*2,i*2+1]:
            (q,p,k),pack=material(v,j,digest,meta,panel)
            ix=idx[np.searchsorted(who[idx],q)]
            assert np.array_equal(q,who[ix])
            perm=np.take_along_axis(np.argsort(p,1),items[ix].argsort(1).argsort(1),1)
            align=lambda x,t:np.take_along_axis(x,perm[:,:t],axis=1)
            assert np.array_equal(align(p,300),items[ix]) and np.array_equal(align(k,300),flags[ix])
            mask=tensor(k)
            scores=[]
            for width in [64,300]:
                rows=[]
                for lo in range(0,len(q),48):
                    sl=slice(lo,lo+48)
                    args=features([u[sl] for u in pack],width,mask[sl,:width])
                    z=forward(net,'marks',args,None,None)[0]
                    if lo==0:
                        one=forward(net,'marks',[a[:1] for a in args],None,None)[0]
                        torch.testing.assert_close(one,z[:1],atol=.0001,rtol=.0001)
                    rows.append(z.cpu().numpy())
                scores.append(align(np.concatenate(rows),width))
            head,wide=scores
            np.testing.assert_allclose(head,prior[ix],atol=.001,rtol=.0001)
            # Match the same within-role offset correction as wide_replay.
            out=wide.copy()
            out[:,:64]=prior[ix]
            for known in [False,True]:
                role=flags[ix,:64]==known
                shift=np.where(role,prior[ix]-wide[:,:64],0.).sum(1)/role.sum(1).clip(1)
                out[:,64:]+=np.where(flags[ix,64:]==known,shift[:,None],0.)
            result[ix]=out
    assert np.isfinite(result).all() and np.array_equal(result[:,:64],prior)
    return result

def run():
    verified()
    g,f,tr,b,h=design()
    a=np.load(SOURCE)
    assert str(a['source'])=='marks'
    panel=sha(BASE/'panel.npz')
    assert a['panel']==panel
    q,p,k,prior=[a[key] for key in ('q','p','k','prior')]
    alt=np.load(ORIGINAL)
    assert np.array_equal(q,alt['q']) and np.array_equal(q,np.tile(tr,2))
    assert np.array_equal(np.sort(p,1),np.sort(alt['p'],1))
    assert np.array_equal(np.sort(np.where(k,p,-1),1),np.sort(np.where(alt['k'],alt['p'],-1),1))
    bank=np.load(R/'v332_family/local.npz')
    digest,meta=bank['digest'][:N],bank['meta'][:N]
    x=None
    for i in range(4):
        path=dst(i)
        proof=inputs(i)
        if path.exists():
            assert np.load(path)['proof'].tolist()==proof
            continue
        cp=MEMORY/f'marks{i}.pt'
        w=OLD/f'sampled{i}.pt'
        mk=np.load(cp.with_suffix('.npz'))
        full=np.load(w.with_suffix('.npz'))
        take=b[q]==i
        assert mk['checkpoint']==sha(cp) and full['model']==sha(w)
        assert (b[mk['q']]==i).all() and np.array_equal(full['ev'],q[take])
        for fit in (mk['train'],full['q']):
            assert np.isin(fit,tr[b[tr]!=i]).all() and not np.intersect1d(g[fit],g[q[take]]).size
        if x is None:
            x=start()
            setup(x)
        x.outer=i
        net=Link(False).cuda().eval()
        net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
        t=time.perf_counter()
        vals=reconstruct(i,net,q[take],p[take],k[take],prior[take],digest,meta,panel)
        trained=FixedEffect('sibling_map').cuda().eval()
        trained.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
        order,z=score(trained,x,q[take],p[take],k[take],vals,300)
        logits=np.take_along_axis(z,order.argsort(1),axis=1)
        seconds=time.perf_counter()-t
        save(path,q=q[take],p=p[take],k=k[take],logits=logits,proof=proof,seconds=seconds,
             commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
             peak=torch.cuda.max_memory_allocated()/2**20)
        print('linked trunk',i,len(logits),round(seconds,1),flush=True)
        pace()

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

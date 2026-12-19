"""Replay the two trained decoders before the 64-way truncation point.

Re-use the nested per-view gallery exactly. Keep the original raw summary
moments and allow competition over all 300. In the anchored arm, only the
236 new scores can challenge the original, replayed head.
"""
import time
import numpy as np
import torch
from nest_train import tensor,forward,marks,Link,Lifecycle,LIFE,design,VIEWS,N,R,sha,save,threadpool_limits,fuse
from bridge_fields import BASE,D as INPUT,verified
from link_train import D as MEMORY
from scope_fit import RACE
from setwise_train import pace
from local_history import SLOTS

ROOT=R/'open_competition'
ROOT.mkdir(exist_ok=True)
def path(view,j):return ROOT/f'slate_{view}{j}.npz'

def load_model(i,style):
    nets={};proof={}
    g,_,tr,b,h=design()
    for folder,name,model,tag in [(MEMORY,'marks',Link(False),'marks'),
                                   (LIFE,'joint',Lifecycle(style.shape[1]),'age')]:
        cp=folder/f'{name}{i}.pt'
        a=np.load(cp.with_suffix('.npz'))
        assert a['checkpoint']==sha(cp) and (b[a['q']]==i).all()
        assert np.isin(a['train'],tr[b[tr]!=i]).all()
        if tag=='age':assert np.array_equal(np.unique(a['event_source']),tr[b[tr]!=i])
        assert not np.intersect1d(g[a['train']],g[tr[b[tr]==i]]).size
        model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
        nets[tag]=model.eval().cuda()
        proof[tag]=a
    return nets,proof

def material(view,j,digest,meta,source):
    z=np.load(INPUT/f'{view}{j}.npz')
    assert z['panel']==source
    g,_,tr,b,h=design()
    q,p,s,k=[z[n] for n in ['q','p','s','k']]
    bank=np.load(BASE/f'{view}{j}.npz')['bank']
    assert not (h[bank]==(j^1)).any() and (h[q]==j).all()
    idx=np.full(50000,-1,'i')
    idx[g[bank]]=bank
    ref=idx[p]
    assert np.array_equal(k,ref>=0)
    left,right=SLOTS[view]
    assert not set(left)&set(right)
    a,c=np.where(k)
    for l in range(0,len(a),8192):
        r=slice(l,l+8192)
        assert not (digest[q[a[r]]][:,left,None]==digest[ref[a[r],c[r]]][:,None,right]).any()
    signal=marks(view,q,ref,meta)
    return (q,p,k),[tensor(q).long(),tensor(p).long(),
                    *(tensor(z[name]).float() for name in ('s','cold','raw','review','edge')),
                    tensor(signal).float()]

def features(pack,width,known):
    q=pack[0]
    p,s,cold,raw,r,e,m=[x[:,:width] for x in pack[1:]]
    # Raw moments follow bridge_fit.load, computed on the same 64 products.
    head=raw[:,:64]
    rel=((raw-head.mean(1,True))/head.std(1,keepdim=True).clamp_min(.0001)).clamp(-6,6)
    cx=torch.stack([(s-s[:,9:10])/3,cold/4,(s-cold)/3,known.float()],2)
    return [q,p,s,torch.cat([cx,rel/2],2),r,e,m]

@torch.inference_mode()
def decode(view,j,nets,proof,style,event,digest,meta,source):
    dst=path(view,j)
    if dst.exists():return
    t=time.perf_counter()
    (q,p,k),x=material(view,j,digest,meta,source)
    active=tensor(k)
    answer={}
    for w in [64,300]:
        rows=[]
        for start in range(0,len(q),48):
            sl=slice(start,start+48)
            args=features([u[sl] for u in x],w,active[sl,:w])
            result=[]
            for name,net in nets.items():
                score=forward(net,name,args,style,event)[0]
                if start==0:
                    alone=forward(net,name,[u[:1] for u in args],style,event)[0]
                    torch.testing.assert_close(score[:1],alone,atol=1.e-4,rtol=1.e-4)
                result.append(score)
            rows.append(torch.stack(result,0))
        value=torch.cat(rows,1).cpu().numpy()
        assert np.isfinite(value).all()
        if w==64:
            for n,name in enumerate(nets):
                ref=proof[name]
                part=np.split(np.arange(len(ref['q'])),2)[VIEWS.index(view)]
                part=part[np.argsort(ref['q'][part])]
                assert (np.diff(ref['q'][part])>0).all()
                ix=part[np.searchsorted(ref['q'][part],q)]
                assert np.array_equal(ref['q'][ix],q)
                original=ref['score'][ix]
                np.testing.assert_allclose(value[n],original,atol=.001,rtol=.0001)
                value[n]=original
        answer[w]=fuse(value[0],value[1],k[:,:w])
    wide=answer[300]
    anchored=wide.copy()
    anchored[:,:64]=answer[64]
    # Re-align offsets for candidates outside the original head within
    # each reference group. No label or knowledge of target membership.
    for known in [False,True]:
        mask=k[:,:64]==known
        shift=np.where(mask,answer[64]-wide[:,:64],0.).sum(1)/mask.sum(1).clip(min=1)
        anchored[:,64:]+=np.where(k[:,64:]==known,shift[:,None],0)
    save(dst,q=q,p=p,k=k,head=answer[64],wide=wide,anchored=anchored,source=source,
         seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20,
         models=[str(proof[t]['checkpoint']) for t in nets])
    print(view,j,'replayed',len(q),'seconds',round(time.perf_counter()-t,1),flush=True)

def run():
    verified()
    src=sha(BASE/'panel.npz')
    assert np.load(RACE/'slate_train.npz')['panel']==src
    z=np.load(LIFE/'fields.npz')
    assert np.array_equal(z['donor'],np.where(design()[1]==0)[0])
    style,event=tensor(z['x']),tensor(z['y'])
    b=np.load(R/'v332_family/local.npz')
    digest,meta=b['digest'][:N],b['meta'][:N]
    for i in range(4):
        nets,proof=load_model(i,style)
        for view in VIEWS:
            for j in range(2*i,2*i+2):decode(view,j,nets,proof,style,event,digest,meta,src)
        pace()
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

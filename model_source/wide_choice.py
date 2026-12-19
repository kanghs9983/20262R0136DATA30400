"""Run an unchanged omitted-product final reader on the wider competition.
No future outcome, reference key or query cohort statistic enters the decision.
"""
import time
import numpy as np
import torch
from wide_replay import ROOT,BASE,RACE,LIFE,MEMORY,path,VIEWS,sha,save,design,threadpool_limits,pace
from sibling_fit import start,setup,check,FixedEffect,D

NAMES=['sibling_map','reselect50','unrestricted','preserve50']

def panels():
    a=np.load(RACE/'slate_train.npz')
    q,p,k,s=[a[t] for t in ['q','p','k','prior']]
    key=sha(BASE/'panel.npz')
    assert key==a['panel'] and np.array_equal(*np.split(q,2))
    variants={name:np.full_like(p,np.nan,dtype='f') for name in ['wide','anchored']}
    elapsed=peak=0.
    for view,sl in zip(VIEWS,np.split(np.arange(len(q)),2)):
        for j in range(8):
            z=np.load(path(view,j))
            assert z['source']==key
            assert z['models'].tolist()==[sha(MEMORY/f'marks{j//2}.pt'),sha(LIFE/f'joint{j//2}.pt')]
            ix=sl[np.searchsorted(q[sl],z['q'])]
            assert np.array_equal(q[ix],z['q'])
            order=np.argsort(z['p'],1)
            order=np.take_along_axis(order,p[ix].argsort(1).argsort(1),1)
            take=lambda x:np.take_along_axis(x,order,1)
            assert np.array_equal(take(z['p']),p[ix]) and np.array_equal(take(z['k']),k[ix])
            assert (order[:,:64]<64).all() and np.array_equal(take(z['anchored'])[:,:64],s[ix])
            for tag in variants:variants[tag][ix]=take(z[tag])
            elapsed+=float(z['seconds']);peak=max(peak,float(z['peak']))
    assert all(np.isfinite(v).all() for v in variants.values())
    return (q,p,k,s),variants,elapsed,peak

@torch.inference_mode()
def score(net,x,q,p,k,z,width):
    order=np.argsort(-z,1,kind='stable')[:,:width]
    take=lambda t:np.take_along_axis(t,order,1)
    pack=q,take(p),take(z),take(k)
    check(x,x.outer,pack)
    inp=[torch.as_tensor(v,device='cuda') for v in pack]
    batch=8 if width>50 else 24
    buf=[]
    for j in range(0,len(q),batch):
        group=[v[j:j+batch] for v in inp]
        value=net(x,*group)
        if not j:
            torch.testing.assert_close(value[:1],net(x,*(v[:1] for v in group)),atol=.012,rtol=.002)
        buf.append(value)
    values=torch.cat(buf).cpu().numpy()
    assert np.isfinite(values).all()
    return order,values

def file(i):return ROOT/f'reader{i}.npz'
def model(i):return D/f'sibling_map{i}.pt'
def run():
    (q,p,k,s),arms,_,_=panels()
    g,f,tr,b,h=design()
    assert np.array_equal(q,np.tile(tr,2))
    x=None
    for i in range(4):
        if file(i).exists():continue
        if x is None:
            x=start()
            setup(x)
        x.outer=i
        net=FixedEffect('sibling_map').cuda().eval()
        cp=model(i)
        z=np.load(cp.with_suffix('.npz'))
        assert z['model']==sha(cp) and not np.intersect1d(g[z['q']],g[z['ev']]).size
        net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
        ix=b[q]==i
        assert np.array_equal(q[ix],z['ev'])
        t=time.perf_counter()
        # Re-select only 50 cases from all 300 for the cost-matched control.
        short,front=score(net,x,q[ix],p[ix],k[ix],arms['wide'][ix],50)
        pos,all_scores=score(net,x,q[ix],p[ix],k[ix],arms['anchored'][ix],300)
        logits=np.take_along_axis(all_scores,np.argsort(pos,axis=1),1)
        save(file(i),q=q[ix],p=p[ix],model=sha(cp),short=short,front=front,logits=logits,
             seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20)
        print('omitted',i,'lists',int(ix.sum()),'seconds',round(time.perf_counter()-t,2),flush=True)
        pace()
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

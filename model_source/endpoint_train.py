"""Full-list gradient into the adapted reader with an outer-omission matched posterior."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.preprocessing import normalize
from endpoint_states import (OUT,ROOTX,FileLock,threadpool_limits,design,trainable,tune,
                             checkpoint,finish,save,commit,pause,sha,dest,evidence,CAT,DIR)
from donor_reader import vectors,load
from donor_contrast import measure
from held_screen import get,MENU,calibrate,D
from chance_panel import banks
ARMS=('reset','anchored')
def path(j,a):return DIR/f'{a}_h{j}.pt'
def predictions(i):return DIR/f'predictions{i}.npz'
def seal(i):return [sha(x) for x in (Path(__file__),dest(i),MENU,CAT,D/'court_reader_held.npz')]+evidence()
def task(i):
    g,f,tr,b,h=design()
    assert i in (1,2,3)
    menu=get()
    q0=menu['q']
    assert np.array_equal(q0,tr[b[tr]!=0])
    loc=np.flatnonzero(b[q0]==i)
    q=q0[loc]
    assert np.array_equal(np.unique(h[q]),[2*i,2*i+1])
    bank,_=banks()
    for j in np.unique(h[q]):
        train=q[h[q]==(j^1)]
        test=q[h[q]==j]
        assert not np.isin(g[train],g[test]).any()
        assert not bank[:,4,j,g[train]].any()
        assert not bank[:,4,j^1,g[test]].any()
    docs=normalize(np.load(CAT).astype('f').mean(1))
    old=vectors('fit',15199)
    d=np.flatnonzero(f==0)
    assert not np.intersect1d(g[q],g[d]).size
    mean=old[d].mean(0)
    a=np.load(OUT/'open.npz')
    idx=np.argsort(a['q'])
    pos=idx[np.searchsorted(a['q'][idx],q)]
    assert np.array_equal(a['q'][pos],q)
    base=normalize(old[q]-mean)
    learned=normalize(a['u'][pos]-mean)
    items=menu['items'][:,loc]
    logits=menu['s'][:,loc]
    assert not bank[np.arange(4)[:,None,None]%2,4,h[q][None,:,None],items].any()
    y=items==g[q][None,:,None]
    assert np.max(y[:2].sum((0,2)))<=1
    return dict(q=q,loc=loc,fold=h[q],items=items,mean=mean,cat=docs,base=base,
                learned=learned,y=y,logits=logits,cap=menu['cap'][:,loc])
def restack(ds,keep=None):
    from buyer_population import fit
    from scipy.special import log_softmax
    result=[]
    for p,l,y in zip(ds['items'],ds['logits'],ds['y']):
        xx=np.stack([measure(ds[k],ds['cat'],p) for k in ('base','learned')],2)
        if keep is None:
            result.append(calibrate(l,xx,y,ds['fold'],y.any(1)))
        else:
            # Calibration and gradients for the inner side can see only these rows.
            tr=keep & y.any(1)
            xx=xx.astype('d')
            xx-=xx.mean(1,keepdims=True)
            s=log_softmax(l[keep].astype('d'),1)
            w=fit(log_softmax(l[tr].astype('d'),1),xx[tr],y[tr],np.ones_like(y[tr]))
            result.append(s+xx[keep]@w)
    return np.stack(result)

class Prefix:
    def __init__(self,i,q):
        z=np.load(dest(i))
        assert np.array_equal(z['q'],q) and z['src'].tolist()==evidence()
        self.table=z['x']
        self.off=z['offs']
        self.n=np.diff(self.off)
        assert self.table.shape==(self.off[-1],1024)
    def forward(self,net,r):
        a=np.arange(self.n[r].max())[None,:]
        mask=a<self.n[r,None]
        pos=np.where(mask,self.off[r,None]+a,0)
        s=torch.as_tensor(self.table[pos],device='cuda')
        return finish(net,s,torch.as_tensor(mask,device='cuda'))
def fit_one(ds,j,arm,engine,src,cat,center,check):
    where=path(j,arm)
    net=tune()
    if where.exists():
        z=torch.load(where,map_location='cpu',weights_only=True)
        assert z['src']==src and z['j']==j and z['arm']==arm
        load(net,z['state'])
        return net,z['elapsed']
    assert not check
    start=time.perf_counter()
    # Only positive-support rows on the opposite half. Both views refer
    # to the same buyer, so there is at most one training event per buyer.
    tr=ds['fold']==(j^1)
    active,row,y=np.where(ds['y'][:2,tr])
    ix=np.flatnonzero(tr)[row]
    assert len(ix)==len(np.unique(ix)) and np.all(ds['fold'][ix]==j^1)
    products=ds['items'][active,ix]
    own=ds['learned'][ix]
    if arm=='anchored':
        s=restack(ds,tr)[active,row]
        raw=32*measure(own,ds['cat'],products)
        offset=torch.as_tensor((s-raw).astype('f'),device='cuda')
    else:offset=torch.zeros((len(ix),50),device='cuda')
    par=trainable(net)
    opt=torch.optim.AdamW(par.values(),lr=.0002,weight_decay=.01,fused=True)
    amp=torch.amp.GradScaler('cuda',init_scale=64.)
    stream=np.random.default_rng(304120+j).permutation(len(ix))
    ls=0.
    for n in range(0,len(ix),12):
        if n%240==0:pause()
        pos=stream[n:n+12]
        pos=pos[np.argsort(engine.n[ix[pos]])]
        opt.zero_grad(set_to_none=True)
        total=0.
        for start0 in range(0,len(pos),4):
            r=pos[start0:start0+4]
            vec=F.normalize(engine.forward(net,ix[r])-center)
            if n==0:assert (vec*torch.as_tensor(own[r],device='cuda')).sum(1).min()>.99995
            logits=offset[r]+32*torch.einsum('bd,bkd->bk',vec,cat[products[r]])
            loss=F.cross_entropy(logits,torch.as_tensor(y[r],dtype=torch.long,device='cuda'),reduction='sum')
            amp.scale(loss/len(pos)).backward()
            total=total+loss.detach()
        amp.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(par.values()),1.,error_if_nonfinite=True)
        amp.step(opt)
        amp.update()
        ls+=total.item()
    elapsed=time.perf_counter()-start
    checkpoint(where,src=src,j=int(j),arm=arm,elapsed=elapsed,state=par,commit=commit())
    print('fit',j,arm,len(ix),round(ls/len(ix),4),round(elapsed,2),flush=True)
    return net,elapsed

def run(i,check):
    torch.cuda.reset_peak_memory_stats()
    ds=task(i)
    q=ds['q']
    file=predictions(i)
    src=seal(i)
    if file.exists():
        obj=np.load(file)
        assert obj['src'].tolist()==src and np.array_equal(obj['q'],q)
        if not check:return
    else:assert not check
    cache=Prefix(i,q)
    cat=torch.as_tensor(ds['cat'],device='cuda')
    center=torch.as_tensor(ds['mean'],device='cuda')
    vec=np.empty((2,len(q),1024),'f')
    times=np.zeros((2,2),'d')
    files=[]
    for j in range(2*i,2*i+2):
        ix=np.flatnonzero(ds['fold']==j)
        ore=ix[cache.n[ix].argsort(kind='stable')]
        if check:ore=ore[::13]
        for k,arm in enumerate(ARMS):
            net,ts=fit_one(ds,j,arm,cache,src,cat,center,check)
            files.append(sha(path(j,arm)))
            tic=time.perf_counter()
            with torch.no_grad():
                for l in range(0,len(ore),12):
                    if l%600==0:pause()
                    r=ore[l:l+12]
                    u=F.normalize(cache.forward(net,r)-center)
                    vec[k,r]=u.cpu().numpy()
            if check:
                assert (vec[k,ore]*obj['u'][k,ore]).sum(1).min()>.99995
            times[k]+=(ts,time.perf_counter()-tic)
            del net
    if check:
        assert files==obj['files'].tolist()
        print('endpoint replay',i,flush=True)
    else:
        assert np.allclose(np.linalg.norm(vec,axis=2),1.)
        save(file,q=q,u=vec,times=times,files=files,src=src,commit=commit(),
             peak=torch.cuda.max_memory_allocated()/2**20)
        print('endpoint ready',i,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with FileLock(str(ROOTX/'runner.lock'),timeout=1800),threadpool_limits(2):
        run(int(sys.argv[1]),'--verify' in sys.argv)

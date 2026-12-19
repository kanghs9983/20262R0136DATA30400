"""Full-catalog per-review search with E5 v1 large. Learn how multiple reviews
identify the same product on a disjoint development sample. No pooled quotas
at inference. Keep only the 300 best and exact evidence on archived nominees.
"""
import time,json,os
import numpy as np
import torch
from sklearn.preprocessing import normalize
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from threadpoolctl import threadpool_limits
from v522_benchmark import N,DEV,ROOT,LOCAL,VIEWS,OUT,champion,record,ranks,difference
from large_geometry import read,original,FOLDER,C,route
from local_postings import matrix,field
from fit_large_local import battery_wait
from setwise_train import pace
U=ROOT/'v529_views'
U.mkdir(exist_ok=True)
CMD='python fit_large_local.py --individual && python large_views.py'
ARMS=['v529_witness','v530_catalog']
STOPS=(8,13)
def cuda(x):return torch.as_tensor(x,device='cuda')
def dump(file,**values):
    tmp=file.with_suffix('.partial.npz')
    np.savez(tmp,**values)
    os.replace(tmp,file)

def fit(x,y):
    # Choice conditional on natural negatives. Labels do not affect slates.
    ok=y.any(1)
    x=x[ok].astype('d');y=y[ok]
    x-=x.mean(1,keepdims=True)
    def cost(w):
        s=x@w
        return (logsumexp(s,1)-s[y]).sum()+2*w@w,np.einsum('ij,ijk->k',softmax(s,1)-y,x)+4*w
    res=minimize(cost,np.zeros(x.shape[2]),jac=True,method='L-BFGS-B',
                 bounds=[(0,None)]*x.shape[2],options={'maxiter':120})
    assert res.success and np.isfinite(res.x).all()
    return res.x.astype('f')

class Search:
    def __init__(self):
        q,d=original()
        individual,sec,peak=read('individual',(DEV+4000)*5)
        self.emb_time=sec;self.peak=peak
        self.review=cuda(individual.reshape(len(q),5,-1))
        self.q=cuda(q);self.doc=cuda(d)
        self.metrics=[]
        for k in range(4):
            z=np.load(FOLDER/f'metric{k}.npz')
            ix=z['docs'];x=normalize(q-z['mu']);y=normalize(d[ix]-z['c'])
            u=x@z['M'];v=y@z['M']
            self.metrics.append((cuda(ix),cuda(u),cuda(y),cuda((x*u).sum(1)),cuda((y*v).sum(1))))
        self.other=[]
        for k in range(2):
            z=np.load(ROOT/f'v449_reverse/channel{k}.npz')
            self.other.append((cuda(z['q'].astype('f')),cuda(z['docs'].astype('f'))))
        z=np.load(LOCAL/'layout.npz')
        a=matrix('q')[N:].tocsr()
        a.data=np.sqrt(a.data)*np.log(50001/(z['df']+.5)).astype('f')[a.indices]*(1-.6*z['meta'][a.indices,0])
        self.lex=a
        self.postings=(field('title')+.65*field('store')+.45*field('body')).T.tocsr()
        self.panels={}
        for v in VIEWS:
            p=np.vstack([np.load(ROOT/f'v310_exchange/panel_dev_{v}.npz')['pool'],
                        np.load(OUT/f'v485_joint_market_{v}.npz')['p']])
            self.panels[v]=cuda(p.astype('int64'))
    def features(self,sl,*,return_metric=False):
        # Evidence is relative to the full query-specific background rather
        # than cosine magnitude, which varies markedly across short reviews.
        def scale(a):return (a-a.mean(-1,keepdim=True))/a.std(-1,keepdim=True).clamp(min=1e-6)
        a=scale(self.q[sl]@self.doc.T)
        z=scale(self.review[sl]@self.doc.T)
        # Consensus, isolated clue and robustness if the loudest review is wrong.
        first=z.amax(1)
        last=z.amin(1)
        vote=(z.sum(1)-first-last)/3.
        two=z.topk(2,dim=1).values[:,1]
        hits=(z>=z.topk(100,dim=2).values[:,:,-1:]).sum(1).float()
        strong=(z>=z.topk(10,dim=2).values[:,:,-1:]).sum(1).float()
        b=torch.empty_like(a)
        for i,q,d,qb,db in self.metrics:
            b[:,i]=q[sl]@d.T-.5*(qb[sl,None]+db[None,:])
        e5=[a,scale(b),first,vote,two,last,hits,strong]
        ext=[scale(q[sl]@d.T) for q,d in self.other]
        text=torch.as_tensor((self.lex[sl]@self.postings).toarray().astype('f'),device=a.device).clamp(min=0)
        # Distinct specialist signals. A weak generic review can abstain.
        result=torch.stack(e5+ext+[torch.log1p(text),text.sqrt(),torch.minimum(a,ext[0])],2)
        return (result,b) if return_metric else result

def train(s):
    path=U/'choice.npz'
    dev=U/'dev.npz'
    if path.exists():return dict(np.load(path))
    t=time.perf_counter()
    if not dev.exists():
        rows=[];features=[]
        for i in range(0,DEV,24):
            sl=slice(i,min(i+24,DEV))
            x=s.features(sl)
            # Hard nominations entirely blind to gold. Always take the
            # same number of unique candidates; no ground truth appended.
            pool=torch.zeros_like(x[:,:,0])
            for col in (0,1,2,3,8,9,10):
                ix=x[:,:,col].topk(256,1).indices
                pool.scatter_add_(1,ix,1/(1+torch.arange(256,device='cuda').float()).expand_as(ix))
            ii=pool.topk(640,1).indices
            rows.append(ii.int().cpu().numpy())
            features.append(x.gather(1,ii[:,:,None].expand(-1,-1,x.shape[-1])).cpu().numpy())
            if i%192==0:battery_wait()
        dump(dev,p=np.vstack(rows),x=np.vstack(features),seconds=time.perf_counter()-t)
    t=time.perf_counter()
    z=np.load(dev);p=z['p'];x=z['x']
    assert np.isfinite(x).all() and (np.diff(np.sort(p,1),axis=1)>0).all()
    gold=np.load(LOCAL/'layout.npz')['gold']
    g=gold[N:N+DEV]
    fold=np.load(OUT/'control.npz')['fold']
    assert np.array_equal(fold[:DEV],fold[DEV:]) and not np.intersect1d(g,gold[N+DEV:]).size
    fold=fold[:DEV]
    y=p==g[:,None]
    payload={}
    for key,n in zip(ARMS,STOPS):
        w=[]
        for j in range(5):
            keep=fold!=j
            assert not np.intersect1d(g[keep],g[~keep]).size
            w.append(fit(x[keep,:,:n],y[keep]))
        w.append(fit(x[:,:,:n],y))
        payload[key]=np.vstack(w)
    payload['which']=np.r_[fold,np.full(4000,5)]
    payload['seconds']=time.perf_counter()-t+float(z['seconds'])
    dump(path,**payload)
    print('development nominations',int(y.sum()),'of',DEV,flush=True)
    return payload

@torch.inference_mode()
def run():
    if all((OUT/(key+'.json')).exists() for key in ARMS):return
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    battery_wait()
    s=Search()
    w=train(s)
    count=DEV+4000
    for start in range(0,count,240):
        f=U/f'part{start}.npz'
        if f.exists():continue
        t=time.perf_counter();data={}
        for i in range(start,min(count,start+240),24):
            sl=slice(i,min(count,i+24))
            x=s.features(sl)
            for view,panel in s.panels.items():
                idx=panel[sl,:,None].expand(-1,-1,x.shape[2])
                data.setdefault('channels_'+view,[]).append(x.gather(1,idx).cpu().numpy())
            for key,n in zip(ARMS,STOPS):
                beta=cuda(w[key][w['which'][sl]])
                score=(x[:,:,:n]*beta[:,None]).sum(2)
                r=score.topk(300,1)
                for name,xr in [('p',r.indices.int()),('s',r.values)]+[(v,score.gather(1,p[sl])) for v,p in s.panels.items()]:
                    data.setdefault(key+name,[]).append(xr.cpu().numpy())
        dump(f,**{k:np.vstack(a) for k,a in data.items()},seconds=time.perf_counter()-t)
        if start%960==0:print('catalog scanned',min(count,start+240),flush=True)
        pace();battery_wait()
    files=[np.load(U/f'part{i}.npz') for i in range(0,count,240)]
    for view,panel in s.panels.items():
        dump(U/f'channels_{view}.npz',p=panel.cpu().numpy(),
             x=np.vstack([f['channels_'+view] for f in files]))
    gold=np.load(LOCAL/'layout.npz')['gold'][N:]
    old=np.load(C/'catalog.npz')['p']
    _,g,a,_=champion()
    assert np.array_equal(gold[DEV:],g)
    for key in ARMS:
        if (OUT/(key+'.json')).exists():continue
        values={name:np.vstack([x[key+name] for x in files]) for name in ['p','s',*VIEWS]}
        p=values['p']
        assert all(np.isfinite(y).all() for y in values.values())
        assert p.shape==(count,300) and (np.diff(np.sort(p,1),axis=1)>0).all()
        dump(U/(key+'.npz'),**values)
        r=ranks(p,gold);b=ranks(old,gold)
        details={}
        for name,sl in [('development',slice(0,DEV)),('held',slice(DEV,None))]:
            details[name]=dict(vs469=difference(r[sl],b[sl]),r10=float((r[sl]<=10).mean()),
                r300=float((r[sl]<=300).mean()),new300=int(((b[sl]>300)&(r[sl]<=300)).sum()))
        for v in VIEWS:
            prev=ranks(np.load(OUT/'v485_joint_market.npz')[v],g)
            miss=ranks(a[v],g)>10
            details[v]=dict(outside=int((miss&(prev>300)&(r[DEV:]<=300)).sum()),
                outside10=int((miss&(prev>300)&(r[DEV:]<=10)).sum()),novel=int((miss&(prev>300)&(r[DEV:]<=300)&(b[DEV:]>300)).sum()))
        t=dict(seconds=sum(float(f['seconds']) for f in files),train=float(w['seconds']),
              embedding_seconds=s.emb_time,peak=max(s.peak,torch.cuda.max_memory_allocated()/2**20),
              scope='shared catalog scan, 800 cross-fitted plus 4000 historical, frozen upstream embeddings')
        record(key,dict.fromkeys(VIEWS,p[DEV:]),CMD,
               'Independent E5 v1 review search'+(' with lexical and task-specific channels' if key==ARMS[1] else ''),t,details)
        print(key,details,flush=True)
if __name__=='__main__':
    with threadpool_limits(2):run()

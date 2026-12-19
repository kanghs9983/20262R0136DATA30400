"""Conditional logistic likelihood over the whole cold slate. Competing
name matches share one vector per occurrence. Center once within the review,
then separately by word using the inner training set only."""
import time
import numpy as np
import torch
from torch.nn.functional import normalize
from token_links import (D,ROUTES,sha,design,parts,batches,panel,inputs,file,save,
                         verified,commit,threadpool_limits)
from late_states import decode
from setwise_train import pace

ARMS=['review_mean','local_word']
def weight(i):return D/f'direction{i}.npz'
def ranks(n):return D/f'shift_{n}.npz'
def gpu(x):return torch.as_tensor(x,device='cuda')

def links(t):
    a=np.load(file(t))
    assert a['inputs'].tolist()==inputs(t)
    q,p,k,s,y=panel(t)
    assert np.array_equal(a['q'],q)
    v=a['candidate']
    assert not k.ravel()[v].any()
    return q,k,s,y,v,a['occ']

class Context:
    def __init__(self):
        clock=time.perf_counter()
        verified()
        g,_,tr,_,_=design()
        self.rows,ln,order,self.key=parts(tr)
        # The union is a loading index only. No right-hand side, frequency,
        # or average is ever computed over this union.
        self.mask=np.zeros(self.rows.size,bool)
        for t in [*ROUTES,*range(4)]:
            self.mask[np.load(file(t))['occ']]=True
        self.loc=self.mask.cumsum(dtype='i')-1
        self.bank=np.empty((self.mask.sum(),1024),np.float16)
        self.proof=[self.key]
        for path,ix in batches(order):
            self.proof.append(sha(path))
            with np.load(path) as z:
                assert z['key']==self.key and np.array_equal(ix,z['ix'])
                a,s=z['x'],z['scale']
            ptr=np.r_[0,ln[ix].cumsum()]
            for l in range(0,len(ix),160):
                part=ix[l:l+160]
                valid=np.arange(96)[None,:]<ln[part,None]
                live=gpu(valid)
                raw=torch.zeros((len(part),96,1024),device='cuda',dtype=torch.float16)
                cut=slice(ptr[l],ptr[l+len(part)])
                raw[live]=decode(gpu(a[cut]),gpu(s[cut]))
                content=gpu(self.rows[part]>103)
                c=(raw.float()*content.unsqueeze(2)).sum(1)/content.sum(1,keepdim=True).clamp_min(1)
                positions=part[:,None]*96+np.arange(96)
                use=self.mask[positions]
                x=normalize((raw.float()-c[:,None,:])[gpu(use)])
                self.bank[self.loc[positions[use]]]=x.half().cpu().numpy()
        assert np.isfinite(self.bank[:2000]).all()
        self.seconds=time.perf_counter()-clock
        print('loaded positions',len(self.bank),round(self.seconds,1),flush=True)

    def features(self,loc,mu=None,freq=None):
        # loc contains only occurrences on this panel. Group repeated
        # appearances in a single request before assigning support.
        w=self.rows.ravel()[loc]
        if mu is None:
            freq=np.bincount(w,minlength=30522)
            mean=torch.zeros((30522,1024),device='cuda')
            for a in range(0,len(loc),32768):
                r=slice(a,a+32768)
                mean.index_add_(0,gpu(w[r]),gpu(self.bank[self.loc[loc[r]]]).float())
            mu=(mean/gpu(freq).float().clamp_min(1)[:,None]).cpu().numpy()
            del mean
        code=loc.astype('i8')//480*30522+w
        _,col,repeat=np.unique(code,return_inverse=True,return_counts=True)
        mass=(freq[w]>=5)/np.sqrt(repeat[col])
        return mu,freq,w,mass.astype('f')

    def vector(self,loc,mu,w):
        for a in range(0,len(loc),30000):
            r=slice(a,a+30000)
            yield r,gpu(self.bank[self.loc[loc[r]]]).float()-gpu(mu[w[r]])

def geometry(loc):
    _,rid,count=np.unique(loc//96,return_inverse=True,return_counts=True)
    return gpu(rid.astype('i')),gpu(count).float()

def smooth(x,rid,count):
    mean=x.new_zeros((len(count),x.shape[1])).index_add_(0,rid,x)/count[:,None]
    return mean.index_select(0,rid)

def summed(t,c,ix,n):
    return t.new_zeros(n*300).index_add_(0,c,t.index_select(0,ix)).view(n,300)

def prepare(t):
    q,k,s,y,c,occ=links(t)
    loc,ix=np.unique(occ,return_inverse=True)
    return q,k,s,y,c,loc,ix.astype('i')

def train(ctx,i,*,weight=weight,arms=ARMS,objective=None):
    if weight(i).exists():
        a=np.load(weight(i))
        assert a['proof'].tolist()==ctx.proof+[sha(file(i))]
        return
    tic=time.perf_counter()
    q,k,s,y,c,loc,ix=prepare(i)
    g,_,tr,b,_=design()
    assert np.isin(tr[loc//480],q).all() and (np.diff(c)>=0).all()
    assert not np.intersect1d(g[q],g[tr[b[tr]==i]]).size
    mu,freq,w,mass=ctx.features(loc)
    rid,count=geometry(loc)
    c,ix,mass=gpu(c),gpu(ix),gpu(mass)[:,None]
    prior=gpu(np.where(k,-1.e6,s)).float()
    target=gpu(y).long()
    objective=objective(s,k) if objective else None
    x=torch.empty((len(loc),1024),device='cuda',dtype=torch.float16)
    for r,v in ctx.vector(loc,mu,w):x[r]=v.half()
    # Independent coefficients. Same isotropic prior precision in both arms.
    # The objective is the proper log likelihood of the exact purchased item.
    # No new labels from individual mentions and no gold-only documents.
    p=torch.zeros((1024,2),device='cuda',requires_grad=True)
    opt=torch.optim.LBFGS([p],lr=1.,max_iter=24,history_size=8,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(set_to_none=True)
        # Explicit backward for the shared wide design avoids retaining
        # millions of gathered feature vectors in the autograd graph.
        with torch.no_grad():
            dot=(x@p.half()).float()
            effect=torch.cat([smooth(dot[:,:1],rid,count),dot[:,1:]],1)*mass
            loss=0.
            grad=[]
            for arm in range(2):
                z=prior+summed(effect[:,arm],c,ix,len(q))
                if objective is None:
                    loss+=torch.nn.functional.cross_entropy(z,target,reduction='sum')
                    r=z.softmax(1)
                    r[torch.arange(len(q),device='cuda'),target]-=1
                else:
                    value,r=objective(z,target)
                    loss+=value
                grad.append(r.new_zeros(len(loc)).index_add_(0,ix,r.flatten().index_select(0,c)))
            dv=torch.stack(grad,1)*mass
            dv[:,:1]=smooth(dv[:,:1],rid,count)
            value=8*p.square().sum()+loss
            p.grad=16*p.detach()+(x.T@dv.half()).float()
            assert torch.isfinite(value) and p.grad.isfinite().all()
            return value
    opt.step(closure)
    with torch.no_grad():
        direction=p.cpu().numpy()
        offset=mu@direction
    assert np.isfinite(direction).all()
    save(weight(i),direction=direction,freq=freq.astype('i'),bias=offset,train=q,labels=arms,
         proof=ctx.proof+[sha(file(i))],seconds=time.perf_counter()-tic,commit=commit(),
         peak=torch.cuda.max_memory_allocated()/2**20)
    print('trained',i,len(q),'norms',np.round(np.linalg.norm(direction,axis=0),3),'sec',round(time.perf_counter()-tic,1),flush=True)

def infer(ctx,n,*,weight=weight,ranks=ranks,arms=ARMS):
    start=time.perf_counter()
    g,_,tr,b,_=design()
    q,k,s,y,c,loc,ix=prepare(n)
    assert np.array_equal(q,np.tile(tr,2))
    # Score each view separately, so a match in the other reference
    # condition can never affect the available tokens or their normalization.
    result=np.zeros((2,*k.shape),'f')
    checks=[sha(file(n))]+[sha(weight(i)) for i in range(4)]
    for i in range(4):
        a=np.load(weight(i))
        assert a['proof'].tolist()==ctx.proof+[sha(file(i))]
        assert not np.intersect1d(g[a['train']],g[tr[b[tr]==i]]).size
        for rows in np.split(np.arange(len(q)),2):
            t=rows[b[q[rows]]==i]
            ids=np.searchsorted(c,rows[[0,-1]]*300+np.array([0,300]))
            use=slice(*ids)
            keep=np.flatnonzero(b[q[c[use]//300]]==i)+ids[0]
            cur,col=np.unique(loc[ix[keep]],return_inverse=True)
            _,_,w,mass=ctx.features(cur,a['bias'],a['freq'])
            rid,count=geometry(cur)
            score=torch.empty((len(cur),2),device='cuda')
            for j in range(0,len(cur),20000):
                r=slice(j,j+20000)
                score[r]=gpu(ctx.bank[ctx.loc[cur[r]]]).float()@gpu(a['direction'])-gpu(a['bias'][w[r]])
            score[:,:1]=smooth(score[:,:1],rid,count)
            x=score.cpu().numpy()*mass[:,None]
            for tag in range(2):
                result[tag,t]=np.bincount(c[keep],weights=x[col,tag],minlength=k.size).reshape(k.shape)[t]
    assert np.isfinite(result).all() and not result[:,k].any()
    if ranks(n).exists():
        old=np.load(ranks(n))
        assert old['proof'].tolist()==checks
        np.testing.assert_allclose(old['change'],result,atol=.00002,rtol=0)
    else:
        save(ranks(n),q=q,change=result,labels=arms,proof=checks,seconds=time.perf_counter()-start,
             prepare=ctx.seconds,commit=commit(),peak=torch.cuda.max_memory_allocated()/2**20)
    print('inferred',n,len(q),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(3):
        ctx=Context()
        for i in range(4):
            train(ctx,i)
            pace()
        for n in ROUTES:infer(ctx,n)

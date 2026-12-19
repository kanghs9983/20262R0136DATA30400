"""v583. Inverse retrieval by randomized presence interventions.

Each listing is shown two bags of about 760 review bundles. One bag contains
a review of that item. The learner sees ONLY an unordered set of similarities
per bag and one bit of bag supervision. No positive insertion, even in training.
At inference differentiate the probability mass by deleting one query at a time.
"""
import time
import numpy as np
import torch
from torch import nn
from scipy.special import logsumexp
from sklearn.preprocessing import normalize
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from v522_benchmark import VIEWS,N,DEV,ROOT,OUT,LOCAL,record,ranks,difference
from local_postings import matrix,field
from large_geometry import route,original,read
from reference_verifier import save
from unindexed_test import blocks,gate
T=ROOT/'v583_inventory'
T.mkdir(exist_ok=True)
K='v583_inventory'
CMD='python inverse_inventory.py'
TOP=32

class Space:
    def __init__(self,*,queries=None,counts=None):
        self.g,self.group=route()
        tr=read('fit',N)[0]
        ev,d=original()
        assert (queries is None)==(counts is None)
        self.q=normalize((np.vstack([tr,ev]) if queries is None else queries)-tr.mean(0))
        self.d=normalize(d-d.mean(0))
        z=np.load(LOCAL/'layout.npz')
        w=np.sqrt(np.log(50001/(.5+z['df']))*(1-.6*z['meta'][:,0])).astype('f')
        def weight(x):
            x.data*=w[x.indices]
            return normalize(x)
        a=matrix('q') if counts is None else counts.copy()
        assert len(self.q)==a.shape[0] and a.shape[1]==len(w) and a.data.min()>=1 and a.data.max()<=5
        rep=a.copy()
        rep.data=np.maximum(rep.data-1,0)
        rep.eliminate_zeros()
        a.data=np.sqrt(a.data)
        self.words=weight(a);self.repeat=weight(rep)
        self.catalog=[weight(field(c)) for c in ('title','body','store')]

    def compute(self,q,docs):
        # Input rows are products and columns are possible customers.
        e=self.d[docs]@self.q[q].T
        a=self.words[q].T.tocsr()
        b=self.repeat[q].T.tocsr()
        fields=[f[docs] for f in self.catalog]
        t,h,s=[(f@a).toarray() for f in fields]
        repeated=((fields[0]+fields[1])@b).toarray()
        return np.stack([e,t,h,s,repeated],2).astype('f')

def nominate(x):
    value=x[:,:,0]+x[:,:,1]+x[:,:,2]+x[:,:,3]+.5*x[:,:,4]
    idx=np.argpartition(-value,TOP-1,1)[:,:TOP]
    return x[np.arange(len(x))[:,None],idx],idx

def bags(space,j):
    dest=T/f'bag{j}.npz'
    if dest.exists():return np.load(dest)
    t=time.perf_counter()
    g=space.g
    group=space.group
    rng=np.random.default_rng(304583+j)
    slots=rng.permutation(np.flatnonzero(group[g]!=j))
    assert len(set(g[slots])&set(np.flatnonzero(group==j)))==0
    parts=np.array_split(slots,15)
    xs=[];ys=[];upper=0
    for i,part in enumerate(parts):
        absent=parts[(i+1)%len(parts)]
        assert not np.intersect1d(g[absent],g[part]).size
        # Both arms see exactly the same query inventory and are balanced
        # at the product level. Identities and row order are not inputs.
        docs=g[np.r_[part,absent]]
        raw=space.compute(part,docs)
        bag,take=nominate(raw)
        xs.append(bag)
        ys.append(np.arange(len(docs))<len(part))
        upper+=int((part[take[:len(part)]]==part[:,None]).any(1).sum())
    x=np.concatenate(xs);y=np.concatenate(ys)
    order=rng.permutation(len(y))
    save(dest,x=x[order],y=y[order],upper=upper,seconds=time.perf_counter()-t)
    print('bag',j,len(x),'positives remaining',upper,'seconds',round(time.perf_counter()-t,1),flush=True)
    return np.load(dest)

class Inventory(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(5,24),nn.SiLU(),nn.Linear(24,1))
    def forward(self,a):return self.net(a).squeeze(-1)
    def exists(self,a):
        # Independent item causes, at most one latent visitor with an outside option.
        return torch.logsumexp(self(a),1)-np.log(a.shape[1])

def train(j,data):
    torch.manual_seed(304583+j)
    model=Inventory()
    path=T/f'learner{j}.pt'
    if not path.exists():
        t=time.perf_counter()
        X=data['x'];y=torch.as_tensor(data['y'].astype('f'))
        mean=X.mean((0,1),dtype='d').astype('f')
        scale=np.maximum(.002,X.std((0,1),dtype='d').astype('f'))
        a=torch.from_numpy((X-mean)/scale)
        opt=torch.optim.AdamW(model.parameters(),lr=.006)
        for _ in range(16):
            for idx in torch.randperm(len(y)).split(256):
                loss=nn.functional.binary_cross_entropy_with_logits(model.exists(a[idx]),y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            score=model.exists(a)
            assert torch.isfinite(score).all()
            torch.testing.assert_close(score[:60],model.exists(a[:60].flip(1)),atol=2e-5,rtol=2e-5)
        torch.save(dict(params=model.state_dict(),mean=torch.from_numpy(mean),scale=torch.from_numpy(scale),
                        seconds=time.perf_counter()-t),path.with_suffix('.partial.pt'))
        path.with_suffix('.partial.pt').replace(path)
    z=torch.load(path,weights_only=True,map_location='cpu')
    model.load_state_dict(z['params'])
    return model.eval(),z

@torch.inference_mode()
def evaluate(space,j,model,z):
    path=T/f'dev{j}.npz'
    if path.exists():return np.load(path)
    t=time.perf_counter()
    docs=np.flatnonzero(space.group==j)
    q=N+np.arange(DEV)
    outputs=[];bags=[];direct=[]
    for i in range(0,len(docs),768):
        p=docs[i:i+768]
        x=space.compute(q,p)
        _,ix=nominate(x)
        u=model((torch.from_numpy(x)-z['mean'])/z['scale']).numpy()
        best=np.take_along_axis(u,ix,1)
        # Calibrated bag score. Each query competes against other buyers AND
        # no buyer. Remove its own contribution before computing pressure.
        a=np.exp(np.clip(best.astype('d'),-45,45))/TOP
        total=a.sum(1,keepdims=True)
        penalty=np.broadcast_to(np.log1p(total),u.shape).copy()
        penalty[np.arange(len(p))[:,None],ix]=np.log1p(np.maximum(0.,total-a))
        outputs.append((u-penalty).astype('f'))
        bags.append(logsumexp(best,1)-np.log(TOP))
        direct.append(u)
    save(path,docs=docs,logits=np.vstack(outputs).T,raw=np.vstack(direct).T,
         presence=np.concatenate(bags),seconds=time.perf_counter()-t)
    print('evaluated block',j,len(docs),round(time.perf_counter()-t,1),flush=True)
    return np.load(path)

def run():
    if (OUT/'v584_occupancy.json').exists():return
    path=T/'development.npz'
    if not path.exists():
        space=Space()
        train_sec=0.;test_sec=0.
        raw=np.empty((DEV,50000),'f');val=np.empty_like(raw)
        presence=np.full(50000,np.nan)
        for j in range(4):
            b=bags(space,j)
            model,z=train(j,b)
            train_sec+=float(b['seconds'])+z['seconds']
            a=evaluate(space,j,model,z)
            test_sec+=float(a['seconds'])
            docs=a['docs']
            presence[docs]=a['presence']
            val[:,docs]=a['logits'];raw[:,docs]=a['raw']
        assert np.isfinite(val).all() and np.isfinite(presence).all()
        save(path,logits=val,raw=raw,presence=presence,train=train_sec,test=test_sec)
    src=np.load(path)
    val=src['logits'];raw=src['raw']
    g=np.load(LOCAL/'layout.npz')['gold']
    y=g[N:N+DEV]
    # Controls for occupancy come from other disjoint labeled product groups.
    # Neither positives nor these negative products supplied a training event.
    support=src['presence'][g[N:]]
    auc=roc_auc_score(np.arange(len(support))<DEV,support)
    def top(x):
        i=np.argpartition(-x,299,1)[:,:300]
        return np.take_along_axis(i,np.argsort(-np.take_along_axis(x,i,1),axis=1),1)
    a=top(val);b=top(raw)
    fold=np.load(ROOT/'v531_innovation/controls.npz')['fold'][:DEV]
    detail=dict(held_inventory_auc=auc,raw_hits=int((ranks(b,y)<=10).sum()),corrected_hits=int((ranks(a,y)<=10).sum()))
    print(detail,flush=True)
    record(K,dict.fromkeys(VIEWS,a),CMD,'Inverse product presence with randomized bags versus no competitor',
           dict(train=float(src['train']),seconds=float(src['test']),scope='frozen role vectors, sparse fields and bag network'),
           detail,dev=('inventory_raw',dict.fromkeys(VIEWS,b),fold))
    p,k=blocks(True)
    # Only use the deletion effect. Do not re-add text similarity.
    tic=time.perf_counter()
    delta=(val-raw)[np.tile(np.arange(DEV),2)[:,None],p]
    gate('v584_occupancy',T,np.where(k,0.,delta),CMD,'Unindexed competing buyer evidence learned from randomized exposure',
         time.perf_counter()-tic,details=dict(source=K,shared_prediction_time=True))
if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):run()

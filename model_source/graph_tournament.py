"""Run paired ablations on training products, never on archived errors."""
import sys,time,subprocess
import numpy as np
import torch
from torch.nn import functional as F
from graph_inputs import ROOT,FILE,CAT,origin,key,save,design,sha,threadpool_limits
from fixed_lane import ROUTES,instrument,collect,preserve,D,outcome
from slate_gnn import ARMS,Comparison,features,endpoints,reconnect

LOCK=ROOT/'choices.npz'
STEPS=9
BATCH=64

class ReviewGraph:
    key='review_graph'
    command='python graph_inputs.py && python graph_tournament.py'
    labels=['sibling_map']+ARMS
    primary='graph_mlp'
    def __init__(self):
        z=np.load(FILE)
        assert z['proof'].tolist()==origin()
        self.keys,self.x=z['keys'],z['x']
        self.cost=float(z['seconds'])
    def proof(self):
        return [sha(FILE)]+[sha(ROOT/f'{tag}_{i}.pt') for i in range(4) for tag in ARMS]
    def seconds(self):return self.cost
    def peak(self):return float(np.load(LOCK)['peak'])

    def panel(self,q,p,k,s):
        keys=key(q,p)[~k]
        idx=np.searchsorted(self.keys,keys)
        assert np.array_equal(self.keys[idx],keys)
        x=np.zeros((*p.shape,5,8),'f')
        x[~k]=self.x[idx]
        valid=torch.as_tensor(~k,device='cuda')
        vals=torch.as_tensor(s,dtype=torch.float,device='cuda')
        v=features(torch.from_numpy(x).cuda(),vals,valid)
        by_item=torch.as_tensor(p,device='cuda',dtype=torch.long)
        known=[];placebo=[]
        for l in range(0,len(p),128):
            sl=slice(l,l+128)
            a=self.catalog[by_item[sl]].transpose(1,2)
            pair=(a@a.transpose(2,3)).transpose(1,2).transpose(2,3).float()
            known.append(endpoints(pair,valid[sl]))
            placebo.append(endpoints(reconnect(vals[sl],valid[sl],pair),valid[sl]))
        def merge(parts):return tuple(torch.cat(y) for y in zip(*parts))
        return (vals,valid,v),merge(known),merge(placebo)

def take(panel,arm):
    common,real,fake=panel
    return common+(fake if arm=='rewired' else real)

def fit(i,arm,panel,y,model_class=Comparison,directory=ROOT):
    torch.manual_seed(304087)
    inputs=take(panel,arm)
    s,ok,x=inputs[:3]
    mu=x[ok].mean((0,1))
    std=x[ok].std((0,1)).clamp_min(.0001)
    net=model_class(mu,std).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.04,fused=True)
    for _ in range(STEPS):
        for ix in torch.randperm(len(y),device='cuda').split(BATCH):
            opt.zero_grad(set_to_none=True)
            z=net(*(u[ix] for u in inputs),arm)
            loss=F.cross_entropy(z.masked_fill(~ok[ix],-1.e5),y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
    net.eval()
    dst=directory/f'{arm}_{i}.pt'
    if dst.exists():
        old=torch.load(dst,map_location='cpu',weights_only=True)
        for k,v in net.state_dict().items():torch.testing.assert_close(old[k],v.cpu(),atol=2.e-4,rtol=.001)
    else:torch.save(net.state_dict(),dst)
    return net

@torch.no_grad()
def predict(net,panel,arm):
    v=take(panel,arm)
    z=torch.cat([net(*(u[j:j+128] for u in v),arm) for j in range(0,len(v[0]),128)])
    assert z.isfinite().all() and torch.equal(z[~v[1]],v[0][~v[1]])
    torch.testing.assert_close(z[:1],net(*(u[:1] for u in v),arm),atol=2.e-5,rtol=2.e-5)
    return z.cpu().numpy()

def run(reader):
    if LOCK.exists():return
    reader.catalog=torch.from_numpy(np.load(CAT)).cuda()
    g,f,tr,b,h=design()
    data=[collect('sibling_map',tag)[:2] for tag in ROUTES]
    q=data[0][0][0]
    dims=(2,len(reader.labels),len(q),50)
    orders=np.full(dims,-1,'i2')
    logits=np.full(dims,np.nan,'f')
    timing=[];sources=[]
    for i in range(4):
        row,p,k,s,proofs=instrument(i)
        ix=b[q]==i
        sources.extend(proofs)
        assert not np.intersect1d(g[q[ix]],g[row]).size
        truth=(p==g[row,None])&~k
        live=truth.any(1)&((~k).sum(1)>1)
        assert np.unique(row[live]).size==live.sum()
        train=torch.as_tensor(truth[live].argmax(1),device='cuda',dtype=torch.long)
        t=time.perf_counter()
        panel=reader.panel(row[live],p[live],k[live],s[live])
        nets={arm:fit(i,arm,panel,train) for arm in ARMS}
        del panel
        torch.cuda.synchronize()
        train_time=time.perf_counter()-t
        t=time.perf_counter()
        for j,((who,products,known,_),base) in enumerate(data):
            assert np.array_equal(q,who)
            mask,val=known[ix],base[ix]
            outer=reader.panel(q[ix],products[ix,:50],mask,val)
            logits[j,0,ix]=val
            orders[j,0,ix]=preserve(val,mask,val)
            for l,arm in enumerate(ARMS,1):
                logits[j,l,ix]=predict(nets[arm],outer,arm)
                orders[j,l,ix]=preserve(val,mask,logits[j,l,ix])
            del outer
        timing.append((train_time,time.perf_counter()-t))
        print('fold',i,len(train),'fit / eval',np.round(timing[-1],1),flush=True)
    assert np.isfinite(logits).all() and (orders>=0).all()
    save(LOCK,q=q,orders=orders,logits=logits,labels=reader.labels,hashes=reader.proof(),
         readers=[sha(D/f'sibling_map{i}.npz') for i in range(4)],sources=sources,times=timing,
         peak=torch.cuda.max_memory_allocated()/2**20,
         commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(3):
        reader=ReviewGraph()
        verify='--verify' in sys.argv
        if not verify:run(reader)
        print('advance',outcome(ROOT,reader,verify)['advance'])

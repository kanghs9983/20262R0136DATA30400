"""v294. Fit a permutation-invariant residual from five different review witnesses.
Only out-of-fold task-only controls are used for supervised offsets.
"""
import time
import numpy as np
import lightgbm as lgb
import torch
from torch import nn
from torch.nn import functional as F
from fusion_benchmark import DIR,LOCAL
from local_postings import N,DEV

def oof(z):
    dst=DIR/'oof_conditional.npz'
    if dst.exists():return
    t=time.perf_counter()
    fold=np.load(LOCAL/'crossfit.npz')['fold']
    y=z['pool'][:N]==np.load(LOCAL/'layout.npz')['gold'][:N,None]
    X=np.concatenate([np.load(DIR/'literal.npz')['x'][:N],np.log1p(z['positions'][:N]).astype('f'),
                      np.load(DIR/'interaction.npz')['sim'][:N,:,2:].astype('f')],2)
    result=np.empty(y.shape,'f')
    for k in range(4):
        tr,ev=fold!=k,fold==k
        model=lgb.LGBMClassifier(n_estimators=145,num_leaves=31,learning_rate=.07,max_bin=127,
            min_child_samples=100,reg_lambda=6,random_state=304289,n_jobs=6,force_col_wise=True,verbosity=-1)
        model.fit(X[tr].reshape(-1,X.shape[2]),y[tr].ravel())
        pred=model.booster_.predict(X[ev].reshape(-1,X.shape[2]),num_threads=6,raw_score=True)
        result[ev]=pred.reshape(-1,64)
        print('offsets',k,round(time.perf_counter()-t,1),flush=True)
    np.savez(dst,score=result,seconds=time.perf_counter()-t)

class SetExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.pair=nn.Sequential(nn.Linear(36,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU())
        self.gate=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        self.readout=nn.Sequential(nn.Linear(24*3+2,40),nn.SiLU(),nn.Dropout(.12),nn.Linear(40,1))

    def forward(self,x,d):
        # Each witness competes over the same set of products. A review that
        # supports the entire slate has little relative information.
        a=self.pair(torch.cat((x,x-x.mean(1,keepdim=True)),-1))
        ctx=torch.cat([a.amax(1),a.mean(1)],-1)
        gate=self.gate(ctx).softmax(1)
        h=torch.cat([a.amax(2),a.mean(2),(a*gate[:,None]).sum(2),d],-1)
        return self.readout(h).squeeze(-1)

def run():
    dst=DIR/'slate_net.npz'
    if dst.exists():return
    z=np.load(DIR/'panel.npz')
    oof(z)
    torch.manual_seed(304294)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    def put(x):return torch.as_tensor(x,device=device)
    t=time.perf_counter()
    a=np.load(DIR/'interaction.npz')
    x=a['x'].astype('f')
    extra=a['sim'][:,:,:2].astype('f')
    scale={}
    def standardize(arr,k):
        v=arr[:N:5].reshape(-1,arr.shape[-1])
        mu=v.mean(0,dtype='d').astype('f')
        sd=np.std(v,0,dtype='d').clip(min=.0001).astype('f')
        scale[k+'mean']=mu;scale[k+'sd']=sd
        arr-=mu;arr/=sd
        return put(np.clip(arr,-6,6).astype('float16'))
    x=standardize(x,'edge');d=standardize(extra,'doc')
    y=z['pool'][:N]==np.load(LOCAL/'layout.npz')['gold'][:N,None]
    ix=put(np.flatnonzero(y.any(1)))
    target=put(y.argmax(1))
    ctrl=np.load(DIR/'oof_conditional.npz')
    score=put(ctrl['score'])
    model=SetExpert().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03)
    for epoch in range(10):
        totals=[]
        if epoch==8:opt.param_groups[0]['lr']=.0006
        for rows in ix[torch.randperm(len(ix),device=device)].split(128):
            add=model(x[rows].float(),d[rows].float())
            loss=F.cross_entropy(score[rows]+add,target[rows])+.002*add.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step()
            totals.append(loss.detach())
        if epoch in [0,9]:print('conditional',epoch+1,float(torch.stack(totals).mean()),flush=True)
    torch.save(model.state_dict(),DIR/'set_expert.pt')
    train=time.perf_counter()-t
    t=time.perf_counter()
    model.eval()
    with torch.no_grad():
        delta=torch.cat([model(a.float(),b.float()) for a,b in zip(x[N:].split(128),d[N:].split(128))]).cpu().numpy()
    assert np.isfinite(delta).all()
    np.savez(dst,delta=delta,train=train,offset_fit=float(ctrl['seconds']),seconds=time.perf_counter()-t,
             peak=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else np.nan,**scale)

if __name__=='__main__':run()

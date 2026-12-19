"""Out-of-product evaluation of the last reader. The inner input is the
two-exclusion judge, never its own fitted decoder. The outer predictions
use the actual held decoder slates. The inner/outer gap is measured explicitly."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from scope_data import D,R,sha,save,design
from bridge_nested import folder,parts,stem
from bridge_cross import WIDTH,BATCH,SEED,EPOCHS,Reader,Inputs,predict,threadpool_limits
from strong_bank import VIEWS
from strong_match import rank,bins
from link_end import LINK
from race_joint import D as RACE

def source(root,phase):
    a=np.load(root/f'slate_{phase}.npz')
    return tuple(a[key] if key=='q' else a[key][:,:WIDTH] for key in ('q','p','prior','k'))
def train_inputs(i):
    if i==4:return source(RACE,'train')
    g,f,tr,b,h=design()
    blocks=[]
    for v in VIEWS:
        for j in parts(i):
            src=folder(i)/f'train{v}{j}.npz'
            z=np.load(src)
            q=z['q']
            assert (h[q]==j).all()
            hist=np.load(folder(i)/f'{v}{j}.npz')['bank']
            fit=np.load(stem(i,j//2).with_suffix('.npz'))['train']
            assert not np.isin(b[fit],[i,j//2]).any()
            assert (b[hist]!=i).all() and (h[hist]!=(j^1)).all()
            assert not np.isin(q,np.load(folder(i)/f'{v}{j^1}.npz')['bank']).any()
            blocks.append((q,z['p'][:,:WIDTH],z['s'][:,:WIDTH],z['k'][:,:WIDTH]))
    out=tuple(np.concatenate(x) for x in zip(*blocks))
    assert np.array_equal(np.unique(out[0]),tr[b[tr]!=i])
    return out

def tensors(block):
    q,p,s,k=block
    assert np.array_equal(*np.split(q,2))
    assert np.isfinite(s).all() and (np.diff(s,axis=1)<=0).all()
    assert (np.diff(np.sort(p,axis=1),axis=1)>0).all()
    return tuple(torch.as_tensor(x,device='cuda') for x in block)

def schedule(q,p):
    g=design()[0]
    hit=p==g[q,None]
    y=np.where(hit.any(1),hit.argmax(1),-1)
    assert np.array_equal(*np.split(q,2))
    n=len(q)//2
    rng=np.random.default_rng(SEED+211)
    choice=rng.integers(0,2,n)
    steps=[]
    for j in range(EPOCHS):
        view=np.arange(n)+n*((choice+j)%2)
        steps.append(rng.permutation(view[y[view]>=0]))
    assert np.array_equal(np.sort(np.concatenate(steps)),np.flatnonzero(y>=0))
    return steps,torch.as_tensor(y,device='cuda')

def fit(i,data,name,matched=None,factory=None,transfer=RACE):
    path=D/f'{name}{i}.npz'
    if path.exists():
        assert np.load(path)['model']==sha(path.with_suffix('.pt'))
        return
    g,f,tr,b,h=design()
    if factory is None:
        assert (name=='original' and matched is None) or (name=='nested' and matched is not None)
    else:
        assert matched is not None and name not in ['original','nested']
    train=train_inputs(i) if matched is None else matched
    q,p,s,k=train
    batches,y=schedule(q,p)
    inp=tensors(train)
    torch.manual_seed(SEED+212)
    assert i in range(4) or (i==4 and factory is not None and (f[q]<3).all())
    model=(Reader(True) if factory is None else factory(name)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.02,fused=True)
    scale=torch.amp.GradScaler('cuda',init_scale=256)
    history=[]
    start=time.perf_counter()
    for order in batches:
        total=torch.zeros((),device='cuda')
        for j in range(0,len(order),BATCH):
            sl=torch.as_tensor(order[j:j+BATCH],device='cuda')
            opt.zero_grad(set_to_none=True)
            z=model(data,*(a[sl] for a in inp))
            loss=F.cross_entropy(z,y[sl])
            if factory is not None:loss=loss+model.auxiliary(y[sl])
            scale.scale(loss).backward()
            scale.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            scale.step(opt);scale.update()
            total+=loss.detach()*len(sl)
        history.append(total.item()/len(order))
        assert np.isfinite(history[-1])
    secs=time.perf_counter()-start
    t=time.perf_counter()
    fields={}
    for tag,root in [('race',RACE),('link',LINK)]:
        if i==4 and root!=transfer:continue
        block=source(root,'train' if i<4 else 'reserve')
        take=b[block[0]]==i if i<4 else np.ones(len(block[0]),bool)
        test=tuple(x[take] for x in block)
        ev=test[0]
        assert not np.isin(g[ev],g[q]).any() and np.all(f[ev]==3 if i==4 else b[ev]==i)
        assert 'ev' not in fields or np.array_equal(ev,fields['ev'])
        fields['ev']=ev
        fields[tag]=predict(model,data,tensors(test))
    elapsed=time.perf_counter()-t
    cp=path.with_suffix('.pt')
    if cp.exists():
        old=torch.load(cp,weights_only=True)
        for key,x in model.state_dict().items():torch.testing.assert_close(old[key],x)
    else:torch.save(model.state_dict(),cp)
    save(path,**fields,q=q,train=np.concatenate(batches),inner=bins(rank(g[q],p)),
         model=sha(cp),seconds=secs,infer=elapsed,loss=history,peak=torch.cuda.max_memory_allocated()/2**20)
    print(name,i,len(q)//2,len(ev)//2,round(secs,2),round(elapsed,2),flush=True)

def run(names):
    torch.set_num_threads(2)
    data=Inputs()
    for i in range(4):
        for name in names:fit(i,data,name)

if __name__=='__main__':
    with threadpool_limits(2):run(['original'])

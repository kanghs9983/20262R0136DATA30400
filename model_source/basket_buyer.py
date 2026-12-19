"""Single-witness likelihood over the complete catalog. Pretrain only on
the dedicated training block. No teacher, group query, or held purchase."""
import sys,time
from pathlib import Path
import torch,numpy as np
from torch import nn
from universe_cache import (C,D,G,BLOCK,groups,files,manifest,check,sha,commit,pace,
                            save,design,threadpool_limits)
ROOT=C/'basket'
P=D/'basket'
for folder in P,ROOT:folder.mkdir(exist_ok=True)
MODEL=P/'single.pt'
EPOCHS=4
def source():return [sha(manifest('donor')),sha(Path(__file__))]
def buyer():
    return nn.Sequential(nn.Linear(4,12),nn.SiLU(),nn.Linear(12,1,bias=False))
def field(x):return x[:,:,6:].reshape(len(x),G,5,4).transpose(1,2).contiguous()
def scores(net,v):
    return net(v).squeeze(-1).float().log_softmax(-1)
def restore():
    state=torch.load(MODEL,weights_only=True,map_location='cpu')
    assert state['source']==source() and state['donors']==groups()['donor'].tolist()
    net=buyer()
    net.load_state_dict(state['net'])
    return net.cuda().eval(),state
def train():
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    q=groups()['donor']
    assert not np.isin(q,groups()['train']).any()
    gold=design()[0]
    info=check('donor')
    paths=files('donor')
    torch.manual_seed(3041205)
    net=buyer().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02,fused=True)
    rng=np.random.default_rng(3041205)
    hist=[]
    tmp=P/'single.partial'
    elapsed=0.
    if tmp.exists():
        init=torch.load(tmp,weights_only=True,map_location='cpu')
        assert init['source']==source() and init['donors']==q.tolist()
        net.load_state_dict(init['net'])
        opt.load_state_dict(init['opt'])
        rng.bit_generator.state=init['rng']
        hist=init['history']
        elapsed=init['seconds']
    for epoch in range(len(hist),EPOCHS):
        loss=torch.zeros((),device='cuda')
        h=torch.zeros((),device='cuda')
        for j,k in enumerate(rng.permutation(len(paths))):
            if epoch==0:assert sha(paths[k])==info['sha'][k]
            a=np.load(paths[k])
            assert len(a)==BLOCK
            for off in np.split(rng.permutation(BLOCK),BLOCK//8):
                inp=field(torch.from_numpy(a[off]).cuda()).float()
                y=torch.tensor(gold[q[k*BLOCK+off]],device='cuda',dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                logp=scores(net,inp)
                nll=-logp.gather(2,y[:,None,None].expand(-1,5,1)).mean()
                nll.backward()
                nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                loss+=nll.detach()*len(y)
                h+=(logp.detach().topk(10,dim=2).indices==y[:,None,None]).sum()
                del inp,logp,nll
            if j%16==0:pace()
        hist.append([float(loss)/len(q),int(h)])
        print('fit only, individual',epoch,hist[-1],round(time.perf_counter()-start,1),flush=True)
        stage=tmp.with_suffix('.stage')
        torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,
                   history=hist,donors=q.tolist(),peak=torch.cuda.max_memory_allocated()/2**20,
                   seconds=time.perf_counter()-start+elapsed,source=source(),commit=commit()),stage)
        stage.replace(tmp)
    tmp.rename(MODEL)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        if not MODEL.exists():
            assert '--verify' not in sys.argv
            train()
        net,state=restore()
        assert len(state['history'])==EPOCHS
        with torch.no_grad():
            x=field(torch.from_numpy(np.load(files('donor')[0],mmap_mode='r')[:3].copy()).cuda()).float()
            y=scores(net,x)
            torch.testing.assert_close(y[:1],scores(net,x[:1]),rtol=1e-4,atol=1e-4)
            torch.testing.assert_close(y.flip(1),scores(net,x.flip(1)),rtol=1.e-4,atol=1.e-4)
            torch.testing.assert_close(y.exp().sum(-1),torch.ones_like(y[:,:,0]),rtol=2e-5,atol=2.e-5)
        print('ready buyer',flush=True)

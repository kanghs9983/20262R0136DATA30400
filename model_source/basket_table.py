"""Compute the complete five-witness moment table locally. A packed
work list contains no buyer vectors, positions, identities or outcomes."""
import time,sys,math
import torch,numpy as np
from basket_buyer import (ROOT,P,MODEL,source,field,scores,restore,
    groups,files,manifest,check,sha,commit,pace,save,design,threadpool_limits,G,BLOCK)
from open_universe import META,dst,NAMES

MAP=ROOT/'assignment.npz'
SEND=P/'anon.npz'
ANSWER=P/'odds.npz'
def proof():return [*source(),sha(MODEL),sha(manifest('train')),sha(META)]
def work():
    _,_,tr,_,_=design()
    a=np.load(META)
    keys=[]
    for i,n in enumerate([*range(4),*NAMES]):
        assert sha(dst(n))==a['files'][i]
        z=np.load(dst(n))
        # Union for storage only. Every entry below is scored independently.
        keys.append((tr.searchsorted(z['q']).astype('i8')[:,None]*G+z['p']).ravel())
    q,p=divmod(np.unique(np.concatenate(keys)),G)
    counts=np.bincount(q)
    width=int(counts.max())
    assert len(counts)==len(tr) and counts.min()>=300
    items=np.full((len(tr),width),-1,'i')
    items[q,np.arange(len(q))-np.repeat(counts.cumsum()-counts,counts)]=p
    return items

def subsets(device):
    k=torch.arange(1,32,device=device)[:,None]
    return ((k>>torch.arange(5,device=device))&1).float()

@torch.inference_mode()
def collect():
    if MAP.exists():
        a=np.load(MAP)
        assert a['proof'].tolist()==proof() and sha(SEND)==a['digest']
        return
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    a=check('train')
    q=a['q']
    net,model=restore()
    assert not np.isin(q,model['donors']).any()
    p=work()
    print('work',p.shape,int((p>=0).sum()),flush=True)
    rng=np.random.default_rng()
    perm=rng.permutation(len(q))
    witness=rng.random((len(q),5)).argsort(1)
    col=rng.random(p.shape,dtype='f').argsort(1)
    table=np.empty((len(q),31),'f')
    score=np.empty((*p.shape,5),'f')
    op=subsets('cuda')
    for j,path in enumerate(files('train')):
        assert sha(path)==a['sha'][j]
        block=np.load(path)
        temporary=ROOT/f'single_{j}.npz'
        if not temporary.exists():
            vals=[]
            for t in range(0,len(block),8):
                x=field(torch.from_numpy(block[t:t+8]).cuda()).float()
                logp=scores(net,x)
                vals.append(logp+math.log(G))
            z=torch.cat(vals)
            save(temporary,x=z.cpu().numpy().astype('f2'),model=sha(MODEL),cache=a['sha'][j])
        b=np.load(temporary)
        assert b['model']==sha(MODEL) and b['cache']==a['sha'][j]
        z=torch.from_numpy(b['x']).cuda().float()
        r=slice(j*BLOCK,j*BLOCK+len(z))
        z=z[torch.arange(len(z))[:,None],witness[r]]
        z=z.log_softmax(-1)+math.log(G)
        mass=torch.cat([(op@x).logsumexp(2)-math.log(G) for x in z.split(6)])
        assert mass[:,[0,1,3,7,15]].abs().max()<.00001
        table[r]=mass.cpu().numpy()
        target=torch.as_tensor(np.take_along_axis(p[r],col[r],1).clip(min=0),device='cuda').long()
        score[r]=z.transpose(1,2).gather(1,target[:,:,None].expand(-1,-1,5)).cpu().numpy()
        if j%20==0:
            print(j,round(time.perf_counter()-start,1),flush=True)
            pace()
    assert np.isfinite(score).all() and np.isfinite(table).all()
    assert np.abs(score).max()<125 and np.abs(table).max()<125
    # Fill unused cells with arbitrary masked cells. These values never
    # affect a normalizer, which is computed over the entire catalog.
    rnd=rng.integers(0,int((p>=0).sum()),size=int((p<0).sum()))
    extra=np.take_along_axis(p,col,1)<0
    score[extra]=score[~extra][rnd]
    save(SEND,ratios=np.rint(score[perm]*128).astype('i2'),
         moments=np.rint(table[perm]*128).astype('i2'))
    save(MAP,p=p,rows=perm.argsort(),cols=col.argsort(1).astype('i2'),
         proof=proof(),q=q,digest=sha(SEND),seconds=time.perf_counter()-start,
         peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
    print('blind basket ready',SEND.stat().st_size,flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):collect()

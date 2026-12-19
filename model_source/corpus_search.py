"""Full-catalog retrieval, independent reserve coverage, and paired calibration.
Inference caches include content-token states for the subsequent late reader.
"""
import time
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from corpus_encoder import OUT,L,N,DEV,WIDTH,gpu,Network,SEP
from v401_benchmark import champion,record,VIEWS,ranks,OUT as LOG
from omitted_gate import evaluate,historical,ROOT

CMD='python corpus_pieces.py && python corpus_encoder.py && python corpus_search.py'
@torch.inference_mode()
def embed(net):
    t=time.perf_counter()
    z=np.load(OUT/'pieces.npz')
    idf=gpu(z['idf'])
    for name,cap in [('title',28),('body',36),('review',16)]:
        finish=OUT/(name+'_encoded.npz')
        if finish.exists():continue
        x=z[name]
        x=gpu(x.reshape(-1,x.shape[-1]))
        flat=np.lib.format.open_memmap(OUT/(name+'_hidden.npy'),mode='w+',dtype='float16',shape=(len(x),cap,WIDTH))
        v=[];ids=[]
        start=time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,len(x),384):
                a=x[i:i+384]
                h,b=net(a)
                # Frequency only, no target alignment during selection. Ignore
                # reserved IDs, break repeated-token ties using first position.
                score=idf[a]-.00001*torch.arange(a.shape[1],device='cuda')
                loc=score.argsort(1,descending=True)[:,:cap].sort(1).values
                token=a.gather(1,loc)
                ids.append(token.cpu().numpy())
                selected=h.gather(1,loc[:,:,None].expand(-1,-1,WIDTH))
                flat[i:i+len(a)]=selected.half().cpu().numpy()
                v.append(b.cpu().numpy())
        flat.flush();del flat
        vec=np.concatenate(v)
        assert np.isfinite(vec).all()
        np.savez(finish,vec=vec,ids=np.concatenate(ids),seconds=time.perf_counter()-start)
        print('encoded',name,len(x),round(time.perf_counter()-t,1),flush=True)
def vectors():
    a,b,c=[np.load(OUT/(name+'_encoded.npz'))['vec'] for name in ('title','body','review')]
    return a,b,c.reshape(-1,5,WIDTH)
def mine():
    dest=OUT/'retrieval.npz'
    if dest.exists():return dict(np.load(dest))
    t=time.perf_counter()
    a,b,c=vectors()
    docs=F.normalize(gpu(a)+gpu(b)).half()
    query=F.normalize(gpu(c[N:].mean(1))).half()
    rank=[];score=[]
    for i in range(0,len(query),96):
        s=query[i:i+96]@docs.T
        y=s.topk(300,dim=1)
        rank.append(y.indices.int().cpu().numpy())
        score.append(y.values.float().cpu().numpy())
    np.savez(dest,p=np.vstack(rank),score=np.vstack(score),seconds=time.perf_counter()-t)
    return dict(np.load(dest))
class Dense:
    def __init__(self):self.vectors=vectors()
    def __call__(self,p,q,k,v,dev):
        a,b,c=self.vectors
        dest=OUT/f'dense_{dev}_{v}.npz'
        if not dest.exists():
            out=[]
            for j in range(0,len(q),48):
                sl=slice(j,j+48)
                parts=[]
                for m in (a,b):
                    r=np.einsum('bij,bkj->bik',m[p[sl]],c[q[sl]])
                    parts.extend([r.mean(2),r.max(2),r.min(2)])
                out.append(np.stack(parts,2)*5)
            np.savez(dest,p=p,x=np.vstack(out))
        src=np.load(dest)
        assert np.array_equal(p,src['p'])
        return src['x']
def run():
    torch.set_num_threads(3);torch.cuda.reset_peak_memory_stats()
    weights=torch.load(OUT/'encoder.pt',map_location='cpu',weights_only=True)
    net=Network().cuda().eval()
    net.load_state_dict(weights['model'])
    embed(net)
    z=mine()
    stats=weights['curve']
    train=stats[-1]['seconds']
    memory=max([s['peak'] for s in stats]+[torch.cuda.max_memory_allocated()/2**20])
    cost=sum(float(np.load(OUT/(n+'_encoded.npz'))['seconds']) for n in ['title','body','review'])
    _,g,anchor,_=champion()
    detail={}
    for v in VIEWS:
        before=ranks(np.load(LOG/'v423_innovation_market.npz')[v],g)
        b=ranks(anchor[v],g);r=ranks(z['p'][DEV:],g)
        detail[v]=dict(outside300=int(((before>300)&(r<=300)).sum()),
                    newly_retrievable=int(((before>300)&(b>10)&(r<=300)).sum()),
                    unique10=int(((before>10)&(b>10)&(r<=10)).sum()))
    record('v428_masked',dict.fromkeys(VIEWS,z['p'][DEV:]),CMD,
           'Local masked pretraining, 50k semantic retrieval, five reviews, no bank',
           dict(train=train,seconds=float(z['seconds'])+cost,peak=memory,scope='full encoding plus catalog search'),detail)
    print('outside',detail,flush=True)
    fn=Dense()
    key='v429_masked_panel'
    info=evaluate(key,fn,CMD,'Denoising retrieval on fixed natural panel',train=train,peak=memory)
    if info['transfer']:
        historical('v430_masked_market',fn,key,CMD,'Denoising retrieval with competitive pricing')
if __name__=='__main__':
    with threadpool_limits(3):run()

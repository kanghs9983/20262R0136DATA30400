"""v431+ mutual attention over task-only contextualized token states.
Two words can be very close only because both are generic. Demand that
matches be distinctive on both sides, with an explicit null alternative.
"""
import numpy as np,time,json,os
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from corpus_encoder import OUT as C,gpu,WIDTH,SEP
from alignment_kernel import Score,train
from omitted_gate import ROOT,evaluate,historical,N
OUT=ROOT/'v431_reciprocal'
OUT.mkdir(exist_ok=True)
CMD='python corpus_search.py && python reciprocal_reader.py'

def states(field):return np.load(C/f'{field}_hidden.npy',mmap_mode='r')
def reduce():
    file=OUT/'pca.npz'
    if not file.exists():
        t=time.perf_counter()
        # Spectral transform from listing words only. Damp anisotropic
        # directions without amplifying the low-variance tail.
        a=states('title')
        ids=np.load(C/'title_encoded.npz')['ids']
        x=a[::5][ids[::5]>SEP].astype('f')
        mean=x.mean(0)
        y=x-mean
        var,vec=np.linalg.eigh(y.T@y/len(y))
        proj=vec[:,-80:]/np.maximum(.05,var[-80:])**.25
        np.savez(file,mean=mean,proj=proj,seconds=time.perf_counter()-t)
    z=np.load(file)
    mean=gpu(z['mean']);w=gpu(z['proj'])
    for field in ('review','title','body'):
        file=OUT/(field+'.npy')
        if file.exists():continue
        a=states(field)
        partial=OUT/(field+'.partial')
        b=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float16,shape=(*a.shape[:2],w.shape[1]))
        for i in range(0,len(a),1024):
            sl=slice(i,i+1024)
            y=(gpu(np.array(a[sl],dtype='f'))-mean)@w
            b[sl]=F.normalize(y,dim=-1).half().cpu().numpy()
        b.flush();del b
        os.replace(partial,file)
def inputs():
    reduce()
    def read(name):
        z=np.load(C/f'{name}_encoded.npz')
        return z['ids'],np.load(OUT/(name+'.npy'),mmap_mode='r')
    ti,t=read('title');bi,b=read('body');ri,r=read('review')
    return dict(doc=gpu(np.concatenate([t,b],1)),query=gpu(np.array(r).reshape(-1,80,80)),
               did=gpu(np.column_stack([ti,bi])),qid=gpu(ri.reshape(-1,80)),
               idf=gpu(np.load(C/'pieces.npz')['idf']))
class Mutual(nn.Module):
    def __init__(self):
        super().__init__()
        self.mapq=nn.Linear(80,48,bias=False)
        self.mapd=nn.Linear(80,48,bias=False)
        self.mapd.load_state_dict(self.mapq.state_dict())
        def block():return nn.Sequential(nn.Linear(8,32),nn.SiLU(),nn.Linear(32,8))
        self.document=block();self.review=block()
        self.review_pool=nn.Sequential(nn.Linear(16,16),nn.SiLU(),nn.Linear(16,8))
        self.end=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))
        self.reciprocal=True
    def forward(self,data,i,p):
        n,m=p.shape
        q=data['qid'][i]
        d=data['did'][p]
        validq=q[:,None]>SEP;validd=d>SEP
        aq=data['query'][i];ad=data['doc'][p]
        u=F.normalize(self.mapq(aq),dim=-1)
        v=F.normalize(self.mapd(ad),dim=-1)
        static=(ad.reshape(n,m*64,-1)@aq.transpose(1,2)).reshape(n,m,64,80)
        corr=(v.reshape(n,m*64,-1)@u.transpose(1,2)).reshape_as(static)
        exact=(d[:,:,:,None]==q[:,None,None,:])
        good=validq[:,:,None,:]&validd[:,:,:,None]
        score=(6*static+5*corr+exact*2.).masked_fill(~good,-1.e3)
        # A fixed dustbin per row and column permits all noisy tokens to abstain.
        send=F.softmax(F.pad(score,(0,1),value=4.5),dim=3)[...,:-1]
        receive=F.softmax(F.pad(score,(0,0,0,1),value=4.5),dim=2)[:,:,:-1]
        common=send*receive if self.reciprocal else torch.zeros_like(send)
        idf=data['idf']
        def fields(axis,attention,mass,side):
            return torch.stack([(score.amax(axis)/10).clamp(min=0),mass,side,
                  (static*attention).sum(axis),(corr*attention).sum(axis),
                  (attention*exact).sum(axis),common.sum(axis),common.amax(axis)],-1)
        first=(torch.arange(64,device=q.device)<28).to(static.dtype).expand_as(d)
        x=fields(3,send,idf[d]/6,first)
        qmass=(idf[q][:,None]/6).expand(n,m,80)
        y=fields(2,receive,qmass,(receive*first.unsqueeze(3)).sum(2))
        dx=self.document(x).float()*validd.unsqueeze(3)
        qx=self.review(y).float()*validq.unsqueeze(3)
        r=qx.reshape(n,m,5,16,8)
        b=self.review_pool(torch.cat([r.sum(3),r.amax(3)],-1)).float()
        z=torch.cat([b.sum(2),b.amax(2),b.amin(2),dx[:,:,:28].sum(2),dx[:,:,28:].sum(2),dx.amax(2)],-1)
        return self.end(z).squeeze(-1).float()

def run():
    torch.manual_seed(304431);torch.set_num_threads(3)
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    d=inputs()
    print('projected',round(time.perf_counter()-t,1),'GPU MiB',round(torch.cuda.memory_allocated()/2**20),flush=True)
    model,result=train(d,directory=OUT,architecture=Mutual)
    learning=json.loads((C/'learning.json').read_text())
    control=OUT/'without'
    control.mkdir(exist_ok=True)
    for enabled in (False,True):
        model.reciprocal=enabled
        fn=Score(model,d,OUT if enabled else control)
        key='v432_reciprocal' if enabled else 'v431_remove_cycle'
        info=evaluate(key,fn,CMD,'Learned query-listing alignments '+('with' if enabled else 'without')+' mutual mass at inference',
                 train=result['train']+learning[-1]['seconds'],peak=result['peak'],extra=dict(loss=result['loss']))
    if info['transfer']:
        historical('v433_reciprocal_market',fn,key,CMD,'Mutual contextual alignment plus competition')
if __name__=='__main__':
    with threadpool_limits(3):run()

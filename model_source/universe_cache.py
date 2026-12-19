"""Dense scalar fields (no text, labels or item identifiers) on a dedicated local SSD."""
import sys,time,os,shutil,json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from threadpoolctl import threadpool_limits
from identity_control import vectors,L,N,verified
from local_postings import field,matrix
from graph_inputs import CAT,origin
from bridge_embed import read,save
from deep_train import commit,pace
from strong_bank import sha,design,OLD as GALLERY

C=Path(os.environ.get('DATA304_NUMERIC_CACHE','cache/numeric'))/'universe_choice'
D=Path('outputs/universe_choice')
D.mkdir(exist_ok=True)
BLOCK=48
G=50000
W=26
def groups():
    _,f,tr,b,_=design()
    a=np.flatnonzero(f==0)
    assert not np.isin(a,tr).any() and len(a)==3840
    return {'donor':a,'train':tr}

def files(tag):
    return [C/f'{tag}_{i:05}.npy' for i in range(0,len(groups()[tag]),BLOCK)]

def manifest(tag):return D/(tag+'.npz')
def proof():
    return [*origin(),sha(GALLERY/'gallery.npz'),sha(L/'q.npz'),sha(L/'rev.npz'),
            *[sha(L/(k+'.npz')) for k in ('title','store','body')]]
def check(tag,full=False):
    a=np.load(manifest(tag))
    assert np.array_equal(a['q'],groups()[tag])
    assert a['proof'].tolist()==proof()
    for p,r,h in zip(files(tag),a['size'],a['sha'],strict=True):
        assert p.stat().st_size==r and (not full or sha(p)==h)
    return a

def scale(x):
    var,mu=torch.var_mean(x,dim=-1,keepdim=True)
    return (x-mu)*torch.rsqrt(var.clamp_min(1.e-10))

class Engine:
    def __init__(self):
        z=np.load(L/'layout.npz')
        idf=np.log(50001/(z['df']+.5)).astype('f')
        wt=idf*(1-.6*z['meta'][:,0])
        agg=matrix('q')[:N].tocsr()
        agg.data=np.sqrt(agg.data)*wt[agg.indices]
        rev=matrix('rev')[:N*5].tocsr().astype('f')
        rev.data=wt[rev.indices].astype('f')
        rare=rev.copy()
        rare.data*=np.maximum(idf[rare.indices]-4.,0.)
        rare.eliminate_zeros()
        self.q=agg.astype('f');self.rev=rev;self.rare=rare
        title=field('title').astype('f')+.65*field('store').astype('f')
        self.d=(title+.45*field('body')).T.tocsr().astype('f')
        self.title=title.T.tocsr()
        def gpu(a):return torch.from_numpy(a).cuda()
        self.query=gpu(vectors('fit',N))
        self.p=gpu(vectors('passage',G))
        self.pc,self.tc=gpu(np.load(CAT).astype('f')).unbind(1)
        self.tc=self.tc.contiguous()
        self.pc=self.pc.contiguous()
        self.mean=self.p.mean(0)
        self.review=gpu(read()[0])
        self.center=self.review[groups()['donor']].mean((0,1))
        self.length=torch.log1p(gpu(np.diff(self.d.tocsc().indptr)).float())
        torch.backends.cuda.matmul.allow_tf32=False

    @torch.no_grad()
    def pack(self,q):
        x=self.query[q]
        xc=normalize(x-self.mean)
        r=normalize(self.review[q]-self.center,dim=2)
        ix=(q[:,None]*5+np.arange(5)).ravel()
        def dots(a,d):
            y=(a@d).toarray()
            return torch.from_numpy(y).cuda()
        text=dots(self.q[q],self.d)
        lex=dots(self.rev[ix],self.d).view(len(q),5,G)
        rare=dots(self.rare[ix],self.title).view(len(q),5,G)
        same=torch.stack([scale(x@self.p.T),scale(xc@self.pc.T),scale(xc@self.tc.T),
                          text.log1p(),text.sqrt(),self.length.expand(len(q),G)],-1)
        faces=torch.stack([scale(r@self.pc.T),scale(r@self.tc.T),
                           lex.log1p(),rare.log1p()],-1).transpose(1,2)
        allx=torch.cat([same,faces.flatten(2)],2)
        assert allx.shape==(len(q),G,W)
        out=allx.half().contiguous().cpu().numpy()
        assert np.isfinite(out).all()
        return out

def run():
    C.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter()
    src=proof()
    net=None
    for tag,rows in groups().items():
        if manifest(tag).exists():
            check(tag)
            continue
        start=time.perf_counter()
        pending=sum(1 for x in files(tag) if not x.exists())
        assert shutil.disk_usage(C).free>2*W*G*BLOCK*pending+2**30
        if net is None:net=Engine()
        dig=[];size=[]
        for j,file in enumerate(files(tag)):
            q=rows[j*BLOCK:(j+1)*BLOCK]
            if not file.exists():
                data=net.pack(q)
                tmp=file.with_suffix('.tmp.npy')
                np.save(tmp,data,allow_pickle=False)
                tmp.rename(file)
            arr=np.load(file,mmap_mode='r')
            assert arr.shape==(len(q),G,W) and arr.dtype==np.float16
            dig.append(sha(file));size.append(file.stat().st_size)
            if j%16==0:
                print(tag,j,'elapsed',round(time.perf_counter()-t0,1),flush=True)
                pace()
        save(manifest(tag),q=rows,sha=dig,size=size,proof=src,seconds=time.perf_counter()-start,
             peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
        print(tag,'ready',len(rows),round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

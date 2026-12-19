"""v332+. Candidate generation for a task-only family verification experiment.
Only 2 slots may query the catalog or reference bank. The other three may only
serve as references. Gold item mappings are used to set up the bank, never for
inserting, deleting or ordering a candidate. New fitting excludes fold 3.
"""
from pathlib import Path
import time
import numpy as np
from scipy import sparse as sp
from sklearn.preprocessing import normalize
import torch
from paired_vectors import Encoder,DEST as VEC
from local_history import inputs,reference,SLOTS,N,H
from local_postings import OUT as LOCAL,field,matrix
from local_witness import bank,aggregate
from main import records,words

OUT=Path('outputs/v332_family')
VIEWS=tuple(SLOTS)
WIDTH=128
FOLD=np.load(LOCAL/'crossfit.npz')['fold']
FIT=np.flatnonzero(FOLD!=3)

def arm(k,view,g):
    if k==4:
        q,inv=reference(view,g,False)
        assert np.array_equal(inv>=0,np.load(LOCAL/'witness.npz')[view+'_reference'])
        return q,inv
    q=np.flatnonzero(FOLD==k)
    active=np.zeros(len(q),bool)
    active[np.random.default_rng(304332+k).permutation(len(q))[:len(q)//2]]=True
    r=q[active if view=='main' else ~active]
    inv=np.full(50000,-1,'i')
    inv[g[r]]=r
    assert (np.isin(g[q],g[r])==(active if view=='main' else ~active)).all()
    return q,inv

@torch.inference_mode()
def static():
    path=OUT/'local.npz'
    if path.exists():return
    start=time.perf_counter()
    g,meta,digest=inputs()
    d=records(Path('data/catalog.json'))
    names=[' '.join(words(row['store']).casefold().split()) for row in d]
    keys={s:i+1 for i,s in enumerate(sorted(set(names)-{'','none','unknown'}))}
    store=np.array([keys.get(s,0) for s in names],'i')
    z=np.load(VEC/'input.npz')
    net=Encoder(int(z['size'])).to('cuda').eval()
    net.load_state_dict(torch.load(VEC/'catalog.pt',map_location='cuda',weights_only=True))
    data={key:torch.as_tensor(z[key],device='cuda') for key in ('title','tw','body','bw')}
    docs=[net.document(data,j) for j in torch.arange(50000,device='cuda').split(512)]
    desc,title,body=[torch.cat(v).half().cpu().numpy() for v in zip(*docs)]
    x,w=[torch.as_tensor(z[t],device='cuda').flatten(0,1) for t in ('review','rw')]
    reviews=torch.cat([net.words(a,b) for a,b in zip(x.split(1024),w.split(1024))])
    # The excluded near duplicate is reference-only and has no v271 vector.
    vec=np.zeros((len(g),5,reviews.shape[1]),np.float16)
    vec[:-1]=reviews.half().cpu().numpy().reshape(-1,5,reviews.shape[1])
    f=bank()[np.ravel(FIT[:,None]*5+np.arange(5))]
    df=f.getnnz(axis=0)
    idf=np.log((len(FIT)*5+1)/(df+.5)).astype('f')
    np.savez(path,g=g,meta=meta,digest=digest,store=store,desc=desc,title=title,body=body,
             vec=vec,idf=idf,common=df>.06*len(FIT)*5,seconds=time.perf_counter()-start)
    print('task-only vectors ready',round(time.perf_counter()-start,1),flush=True)

def population(k,v,g):
    if k!=5:return arm(k,v,g)
    # Larger training bank for scale check, never used for the strict fold 3 test.
    q=np.arange(N)
    known=np.zeros(N,bool)
    known[np.random.default_rng(304332).permutation(N)[:N//2]]=True
    inv=np.full(50000,-1,'i')
    r=q[known if v=='main' else ~known]
    inv[g[r]]=r
    return q,inv

def weighted(a,idf):
    m=a.copy()
    m.data=np.sqrt(a.data*idf[a.indices])
    return normalize(m)

def take_unique(rows):
    return np.stack([a[np.sort(np.unique(a,return_index=True)[1])[:WIDTH]] for a in rows])

@torch.inference_mode()
def build(large=False):
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    static()
    z=np.load(OUT/'local.npz')
    g,vec,meta,digest,idf=[z[k] for k in ('g','vec','meta','digest','idf')]
    def gpu(a):return torch.as_tensor(a,device='cuda',dtype=torch.float32)
    emb=gpu(vec)
    doc=gpu(z['desc']).T
    d=(field('title')+.65*field('store')+.45*field('body')).T.tocsr()
    assert doc.shape[1]==d.shape[1]==50000
    layout=np.load(LOCAL/'layout.npz')
    wt=(np.log(50001/(layout['df']+.5))*(1-.6*layout['meta'][:,0])).astype('f')
    b=bank()
    rev=matrix('rev')
    for v,(l,r) in SLOTS.items():
        assert set(l).isdisjoint(r)
        lex=sum(rev[j::5] for j in l).tocsr()
        lex.data[:]=np.sqrt(lex.data)*wt[lex.indices]
        x,y=[weighted(aggregate(b,t,z['common']),idf) for t in (l,r)]
        qt,rt=[torch.nn.functional.normalize(emb[:,slots].sum(1)) for slots in (l,r)]
        for k in ([5] if large else range(5)):
            dest=OUT/f'pool_{k}_{v}.npz'
            if dest.exists():continue
            t=time.perf_counter()
            rows,inv=population(k,v,g)
            rid=inv[inv>=0]
            if k<4:assert np.isin(rid,rows).all()
            rtvec=rt[rid].T
            ref=y[rid].T.tocsr()
            dates=gpu(meta[rid][:,r,0])
            out=[];scores=[]
            for h in range(0,len(rows),96):
                q=rows[h:h+96]
                den=qt[q]@doc
                prod=gpu((lex[q]@d).toarray())
                mix=den+.35*prod/prod.amax(1,keepdim=True).clamp(min=1.)
                cat=mix.topk(160,1).indices
                sparse=gpu((x[q]@ref).toarray())
                cos=qt[q]@rtvec
                dt=(gpu(meta[q][:,l,0])[:,:,None,None]-dates[None,None]).abs().amin(3)
                clock=torch.log1p(dt/90.).mean(1)
                prob=cos+1.2*sparse-.045*clock
                left=digest[q][:,l]
                ix=prob.topk(64,1).indices
                # Mask exact duplicate texts before nomination.
                dup=(left[:,None,:,None]==digest[rid[ix.cpu().numpy()]][:,:,None,r]).any((2,3))
                if dup.any():
                    for i in np.where(dup.any(1))[0]:
                        same=(left[i,:,None,None]==digest[rid][None,:,r]).any((0,2))
                        prob[i,gpu(same).bool()]=-torch.inf
                    ix=prob.topk(64,1).indices
                memo=g[rid[ix.cpu().numpy()]]
                ca=cat.cpu().numpy()
                p=take_unique(np.column_stack([ca[:,:64],memo,ca[:,64:]])).astype('i')
                panel=torch.as_tensor(p,device='cuda',dtype=torch.long)
                out.append(p)
                scores.append(torch.stack([a.gather(1,panel) for a in (den,prod,mix)],2).cpu().numpy())
            p=np.vstack(out)
            assert (np.diff(np.sort(p,axis=1),axis=1)>0).all()
            np.savez(dest,q=rows,p=p,x=np.vstack(scores),inv=inv,seconds=time.perf_counter()-t,
                     peak=torch.cuda.max_memory_allocated()/2**20)
            print(k,v,len(rows),len(rid),round(time.perf_counter()-t,1),flush=True)

if __name__=='__main__':
    import sys
    build('--large' in sys.argv)

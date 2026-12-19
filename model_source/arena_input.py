"""A common, label-free 50k gallery route for 15,199 fit and 800 dev products."""
from pathlib import Path
import time,json
import numpy as np
from scipy import sparse as sp
from threadpoolctl import threadpool_limits
from identity_control import verified, vectors,sha,N,R,L
from local_postings import field,matrix
from local_teacher import pool_features

D=R/'joint_arena'
D.mkdir(exist_ok=True)
M=N+800
K=300
SEED=304931
VIEWS=('main','alternate')
def save(name,**kw):
    path=D/(name+'.npz')
    assert not path.exists()
    tmp=path.with_suffix('.part.npz')
    np.savez(tmp,**kw)
    tmp.rename(path)
def split():
    z=np.load(L/'layout.npz')
    g=z['gold'][:M]
    assert len(np.unique(g))==M
    fold=np.r_[np.load(L/'crossfit.npz')['fold'],np.full(800,4)]
    assert len(fold)==M and np.array_equal(np.unique(fold),np.arange(5))
    return g,fold

def retrieve():
    import torch
    dst=D/'gallery.npz'
    if dst.exists():return
    start=time.perf_counter()
    docs=vectors('passage',50000)
    q=np.vstack([vectors('fit',N),vectors('query',800)])
    doc=torch.as_tensor(docs,device='cuda')
    query=torch.as_tensor(q,device='cuda')
    norm=torch.nn.functional.normalize
    center=doc.mean(0)
    dc=norm(doc-center);qc=norm(query-center)
    # Query scaling uses only the same item's request and all catalog descriptions.
    z=np.load(L/'layout.npz')
    lex=matrix('q')[:M].tocsr()
    wt=np.log(50001/(z['df']+.5)).astype('f')*(1-.60*z['meta'][:,0])
    lex.data[:]=np.sqrt(lex.data)*wt[lex.indices]
    table=(field('title')+.65*field('store')+.45*field('body')).T.tocsr()
    assert table.shape[1]==50000
    blocks=[]
    for i in range(0,M,96):
        sl=slice(i,i+96)
        sims=[torch.as_tensor((lex[sl]@table).toarray(),device='cuda'),query[sl]@doc.T,qc[sl]@dc.T]
        vote=torch.zeros_like(sims[0]);cols=[]
        for j,x in enumerate(sims):
            idx=x.topk(300,dim=1).indices
            pos=torch.arange(1,301,device='cuda')[None,:].expand_as(idx)
            # Fixed reranker-independent nomination. Tie break on the raw score.
            weight=[1.,.5,.5][j]
            vote.scatter_add_(1,idx,weight/(30.+pos))
            cols.append(x)
        p=vote.topk(K,dim=1).indices
        raw=torch.stack([x.gather(1,p) for x in cols],2)
        blocks.append((p.int().cpu().numpy(),raw.cpu().numpy()))
    p,raw=map(np.vstack,zip(*blocks))
    assert p.shape==(M,K) and (np.diff(np.sort(p),1)>0).all()
    assert np.isfinite(raw).all()
    save('gallery',p=p,raw=raw,seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()/2**20)
    print('retrieved',len(p),round(time.perf_counter()-start,1),flush=True)

def posting(q,ptr,post,plen,p,i):
    n,width=p.shape
    hits=q[np.repeat(np.arange(i,i+n),width)].multiply(ptr[p.ravel()]).tocsr()
    # Low 5 bits indicate *which* reviews witness each token. No review order feature.
    pattern=hits.data%32
    idx=(hits.data//32//pattern).astype('i')
    ct=np.diff(hits.indptr)
    votes=np.array([int(t).bit_count() for t in range(32)],'i')[pattern]
    full=pool_features(post,idx,votes,ct,p.ravel(),plen)
    full=np.delete(full,[8,9],axis=1).reshape(n,width,-1)
    owner=np.repeat(np.arange(n*width),ct)
    f=post[idx]
    idf=f[:,0]
    parts=[]
    for j in range(5):
        take=(pattern&(1<<j))!=0
        b=owner[take]; w=idf[take]; v=f[take]
        def total(x):return np.bincount(b,x,minlength=n*width)
        high=np.zeros(n*width,'f')
        np.maximum.at(high,b,w)
        parts.append(np.stack([total(w),high,total(w*w),total(w*(v[:,4]>0)),total(w*(v[:,5]>0)),
                    total(w*(v[:,6]>0)),total(w*v[:,1]),total(w*v[:,2]),total(w*(votes[take]>1))],1))
    return full,np.stack(parts,1).reshape(n,width,5,-1)

def encode():
    if (D/'static.json').exists():return
    t=time.perf_counter()
    rows=np.arange(M)
    rev=matrix('rev')[:5*M].astype(np.int64)
    q=sum(rev[j::5]*(1<<j) for j in range(5)).tocsr()
    assert q.data.min()>=1 and q.data.max()<=31
    ptr=matrix('ptr')
    ptr.data=(ptr.data//8)*32+1
    post=np.load(L/'post.npy',mmap_mode='r')
    plen=np.log1p(np.diff(ptr.indptr))
    p=np.load(D/'gallery.npz')['p']
    # Unsupervised paired title/body checkpoint. No product-review supervision.
    u=np.load(R/'v332_family/local.npz')
    a=u['vec'][:M].astype('f')
    b=u['title'].astype('f');c=u['body'].astype('f')
    sec=[]
    for i in range(0,M,400):
        path=D/f'fields{i}.npz'
        if path.exists():continue
        t0=time.perf_counter()
        xs=[];rs=[]
        for j in range(i,min(i+400,M),40):
            panel=p[j:j+40]
            x,r=posting(q,ptr,post,plen,panel,j)
            def sim(data):return data[panel]@a[j:j+40].transpose(0,2,1)
            rr=np.concatenate([r,sim(b)[...,None],sim(c)[...,None]],axis=3)
            assert np.isfinite(rr).all() and np.isfinite(x).all()
            xs.append(x.astype('f2'));rs.append(rr.astype('f2'))
        sec.append(time.perf_counter()-t0)
        save('fields'+str(i),x=np.vstack(xs),r=np.vstack(rs),seconds=sec[-1])
        if i%3200==0:print('fields',i,round(sec[-1],1),flush=True)
    (D/'static.json').write_text(json.dumps(dict(rows=M,width=K,elapsed=time.perf_counter()-t,
        panel_sha=sha(D/'gallery.npz'))),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(4):
        verified()
        retrieve()
        encode()

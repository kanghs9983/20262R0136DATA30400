"""Generate new cold contenders. Do not replace or demote a single incumbent here.
New items use the same fold-specific catalog teacher and original gallery normalization.
"""
import numpy as np
import lightgbm as lgb
import time
from sklearn.preprocessing import normalize
from buyer_universe import DIR,nominate,save,design,individual,vectors,verified,threadpool_limits,N
from strong_bank import markets,OLD,VIEWS,R,L
from arena_input import field,matrix,posting
from arena_teacher import assemble
from scope_fit import RACE,WIDTH,D,sha
from scope_residual import collect

EXTRA=64
def nominees(split,g,f,tr):
    if split=='train':
        p=np.full((len(g),300),-1,'i')
        for i in range(4):
            z=np.load(DIR/f'proposal{i}.npz')
            p[z['q']]=z['items'][1]
        assert p[tr].min()>=0
        return p
    assert split=='reserve'
    dst=DIR/'separate_buyers.npz'
    if not dst.exists():
        d=vectors('passage',50000)
        d=normalize(d-d.mean(0))
        x=individual()[0]
        x=normalize(normalize((x-x[f[:N]==0].mean((0,1))).reshape(-1,1024)).reshape(N,5,-1).mean(1))
        rows=np.flatnonzero(f==3)
        y=nominate(d,x,rows,(),True)[0]
        save(dst,q=rows,p=y)
    a=np.load(dst)
    assert np.array_equal(a['q'],np.flatnonzero(f==3))
    p=np.full((len(g),300),-1,'i')
    p[a['q']]=a['p']
    return p

def slates(split):
    dst=DIR/f'{split}_expanded.npz'
    if dst.exists():return dict(np.load(dst))
    g,f,tr,b,h=design()
    base=np.load(RACE/f'slate_{split}.npz')
    q,p,k=[base[t] for t in ('q','p','k')]
    if split=='train':
        (rows,items,_,_),score,_,_=collect('community','race')
        assert np.array_equal(rows,q) and np.array_equal(items,p)
    else:
        a=np.load(D/'community4.npz')
        assert a['model']==sha(D/'community4.pt') and np.array_equal(a['ev'],q)
        assert not np.intersect1d(g[a['q']],g[q]).size
        score=a['race']
    proposals=nominees(split,g,f,tr)
    add=np.full((len(q),EXTRA),-1,'i')
    order=np.full_like(add,-1)
    for v,part in zip(VIEWS,np.split(np.arange(len(q)),2)):
        for j,u,ref in markets(v):
            if j>=9:break
            if (split=='train')!=(j<8):continue
            ix=part[np.searchsorted(q[part],u)]
            active=np.zeros(50000,bool)
            active[g[ref]]=True
            assert np.array_equal(q[ix],u) and np.array_equal(active[p[ix]],k[ix])
            y=proposals[u]
            skip=active[y]|(y[:,:,None]==p[ix,None,:WIDTH]).any(-1)
            pos=skip.argsort(1,kind='stable')[:,:EXTRA]
            assert not np.take_along_axis(skip,pos,1).any()
            order[ix]=pos
            add[ix]=np.take_along_axis(y,pos,1)
    full=np.c_[p[:,:WIDTH],add]
    assert add.min()>=0 and (np.diff(np.sort(full),axis=1)>0).all()
    save(dst,q=q,p=full,k=np.c_[k[:,:WIDTH],np.zeros_like(add,bool)],incumbent=score,positions=order)
    return dict(np.load(dst))

def grade(split):
    dst=DIR/f'{split}_grade.npz'
    if dst.exists():return
    start=time.perf_counter()
    z=slates(split)
    g,f,tr,b,h=design()
    q,p=z['q'],z['p']
    ids=q[:len(q)//2]
    extra=np.hstack(np.split(p[:,WIDTH:],2))
    # Avoid scoring duplicate new items on both masks. Use the opposite arm's
    # presence only for computation sharing, never as a feature or decision.
    uq,inv=np.unique(ids[:,None].astype('int64')*50000+extra,return_inverse=True)
    review=matrix('rev')[:5*N].astype(np.int64)
    qs=sum(review[j::5]*(1<<j) for j in range(5)).tocsr()
    ptr=matrix('ptr')
    ptr.data=(ptr.data//8)*32+1
    post=np.load(L/'post.npy',mmap_mode='r')
    lengths=np.log1p(np.diff(ptr.indptr))
    dt=np.load(L/'layout.npz')
    lex=matrix('q')[:N].tocsr()
    wt=np.log(50001/(dt['df']+.5)).astype('f')*(1-.60*dt['meta'][:,0])
    lex.data[:]=np.sqrt(lex.data)*wt[lex.indices]
    table=(field('title')+.65*field('store')+.45*field('body')).tocsr()
    u=np.load(R/'v332_family/local.npz')
    rv=u['vec'][:N].astype('f')
    title=u['title'].astype('f');body=u['body'].astype('f')
    doc=vectors('passage',50000)
    query=vectors('fit',N)
    dc=normalize(doc-doc.mean(0));qc=normalize(query-doc.mean(0))
    clock=dict(np.load(OLD/'clock.npz'))
    gal=np.load(OLD/'gallery.npz')
    p0,raw=gal['p'],gal['raw']
    refcols=[7,9,14,29,61,62,63,64,66,70,80,81]
    models=[]
    for j in range(4):
        m=np.load(OLD/f'base{j}.npz')
        assert not np.intersect1d(g[m['train']],g[ids[b[ids]==j]]).size
        models.append(lgb.Booster(model_file=str(OLD/f'base{j}.txt')))
    summary=np.full((N,2,len(refcols)),np.nan,'f')
    spread=np.zeros((N,len(refcols)),'f')
    # The matrix product for one document can round differently from the
    # original batch of 300 at the float16 cast. Use the archived ten
    # title/body cosines for a duplicate instead of recomputing them.
    shared=np.zeros((N,300,5,2),'f2')
    for i in np.unique(ids//400)*400:
        a=np.load(OLD/f'fields{i}.npz')
        block=ids[ids//400==i//400]
        shared[block]=a['r'][block-i,:,:,-2:]
        x=assemble(block,p0[block],raw[block],a['x'][block-i],a['r'][block-i],clock)[:,:,refcols]
        summary[block]=np.stack([x.max(1),x.mean(1)],1)
        spread[block]=x.std(1).clip(1.e-4)
    logits=np.full(len(uq),np.nan,'f')
    # Also check scored intersections against the saved omitted prediction.
    from arena_teacher import read
    prior=read()
    checks=0
    for start0 in range(0,len(uq),4096):
        sl=slice(start0,start0+4096)
        y=uq[sl]//50000
        a=uq[sl,None]%50000
        x,r=posting(qs[y],ptr,post,lengths,a,0)
        def sim(d):return d[a]@rv[y].transpose(0,2,1)
        r=np.concatenate([r,sim(title)[...,None],sim(body)[...,None]],3).astype('f2')
        lexical=lex[y].multiply(table[a.ravel()]).sum(1).A1.reshape(a.shape)
        def cos(yq,docs):return np.einsum('ijk,ik->ij',docs[a],yq[y])
        cols=np.stack([lexical,cos(query,doc),cos(qc,dc)],2)
        ii,jj=np.where(a==p0[y])
        cols[ii,0]=raw[y[ii],jj]
        cached=shared[y[ii],jj]
        assert np.allclose(cached,r[ii,0,:,-2:],atol=.001)
        r[ii,0,:,-2:]=cached
        u=assemble(y,a,cols,x.astype('f2'),r,clock)
        sel=u[:,:,refcols]
        u[:,:,-24:-12]=sel-summary[y,0,None]
        u[:,:,-12:]=(sel-summary[y,1,None])/spread[y,None]
        for j,model in enumerate(models):
            mask=b[y]==j
            if mask.any():logits[sl][mask]=model.predict(u[mask,0],raw_score=True,num_threads=3)
        checks+=len(ii)
        assert np.allclose(logits[sl][ii],prior[y[ii],jj],atol=1.e-4)
    assert np.isfinite(logits).all() and checks>0
    scores=np.vstack(np.split(logits[inv.reshape(-1)].reshape(extra.shape),2,1))
    bound=np.sort(prior[q],axis=1)[:,-10]
    save(dst,teacher=scores,threshold=bound,same=checks,source=sha(DIR/f'{split}_expanded.npz'),
         seconds=time.perf_counter()-start)
    print(split,len(uq),checks,round(time.perf_counter()-start,1))

if __name__=='__main__':
    with threadpool_limits(3):
        verified()
        grade('train')
        grade('reserve')

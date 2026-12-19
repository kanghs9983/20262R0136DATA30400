"""Rebuild cold and memory evidence under the same omitted catalog judge, then
calibrate the two likelihoods on the opposite half of its omitted products."""
import time,json
import numpy as np
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from sklearn.preprocessing import normalize
import lightgbm as lgb
from arena_input import matrix,field,posting,threadpool_limits,vectors
from arena_teacher import read,assemble
from strong_bank import D,R,L,N,M,K,SEED,VIEWS,OLD,EXTRA,design,save,sha

def more(dest=D,parts=range(10),judges=None):
    g,f,tr,b,h=design()
    if all((dest/f'full_{v}{j}.npz').exists() for v in VIEWS for j in parts):return
    z=np.load(L/'layout.npz')
    lex=matrix('q')[:M].tocsr()
    wt=np.log(50001/(z['df']+.5)).astype('f')*(1-.60*z['meta'][:,0])
    lex.data[:]=np.sqrt(lex.data)*wt[lex.indices]
    table=(field('title')+.65*field('store')+.45*field('body')).tocsr()
    rev=matrix('rev')[:5*M].astype(np.int64)
    qs=sum(rev[i::5]*(1<<i) for i in range(5)).tocsr()
    ptr=matrix('ptr')
    ptr.data=(ptr.data//8)*32+1
    post=np.load(L/'post.npy',mmap_mode='r')
    lengths=np.log1p(np.diff(ptr.indptr))
    u=np.load(R/'v332_family/local.npz')
    rv=u['vec'][:M].astype('f')
    title=u['title'].astype('f');body=u['body'].astype('f')
    doc=vectors('passage',50000)
    query=np.vstack([vectors('fit',N),vectors('query',800)])
    dc=normalize(doc-doc.mean(0));qc=normalize(query-doc.mean(0))
    clock=dict(np.load(OLD/'clock.npz'))
    if judges is None:
        models=[lgb.Booster(model_file=str(OLD/f'base{j}.txt')) for j in range(4)]
        baseline=read()
    else:
        assert dest!=D
        models,baseline=judges
    gal=np.load(OLD/'gallery.npz')
    p0,raw=gal['p'],gal['raw']
    refcols=[7,9,14,29,61,62,63,64,66,70,80,81]
    summary=np.empty((M,3,len(refcols)),'f')
    for i in range(0,M,400):
        a=np.load(OLD/f'fields{i}.npz')
        q=np.arange(i,min(i+400,M))
        x=assemble(q,p0[q],raw[q],a['x'],a['r'],clock)[:,:,refcols]
        summary[q]=np.stack([x.max(1),x.mean(1),x.std(1).clip(1e-4)],1)
    for v in VIEWS:
        for j in parts:
            name=str(dest.relative_to(D)/f'full_{v}{j}')
            if (D/(name+'.npz')).exists():continue
            src=dest/f'{v}{j}.npz'
            while not src.exists():time.sleep(2)
            t=time.perf_counter()
            z=np.load(src)
            ids,p=z['q'],z['p']
            assert np.array_equal(p[:,:K],p0[ids])
            ext=p[:,K:]
            feats=[];extra=[]
            for l in range(0,len(ids),64):
                a=ext[l:l+64]
                q=ids[l:l+64]
                x,r=posting(qs[q],ptr,post,lengths,a,0)
                def sim(d):return d[a]@rv[q].transpose(0,2,1)
                r=np.concatenate([r,sim(title)[...,None],sim(body)[...,None]],3).astype('f2')
                lexical=lex[np.repeat(q,EXTRA)].multiply(table[a.ravel()]).sum(1).A1.reshape(a.shape)
                def cos(y,x):return np.einsum('ijk,ik->ij',x[a],y[q])
                cols=np.stack([lexical,cos(query,doc),cos(qc,dc)],2)
                u=assemble(q,a,cols,x.astype('f2'),r,clock)
                selected=u[:,:,refcols]
                u[:,:,-24:-12]=selected-summary[q,0,None]
                u[:,:,-12:]=(selected-summary[q,1,None])/summary[q,2,None]
                feats.append(u)
                extra.append(cols)
            x=np.vstack(feats)
            score=np.empty(ext.shape,'f')
            for t0,model in enumerate(models):
                mask=b[ids]==t0
                if mask.any():
                    score[mask]=model.predict(x[mask].reshape(-1,x.shape[-1]),raw_score=True,num_threads=4).reshape(-1,EXTRA)
            s=np.column_stack([baseline[ids],score])
            assert np.isfinite(s).all()
            save(name,q=ids,s=s,raw=np.concatenate([raw[ids],np.vstack(extra)],1),secs=time.perf_counter()-t)
            print(name,round(time.perf_counter()-t,1),flush=True)

def array(view,part,dest=D):
    z=np.load(dest/f'{view}{part}.npz')
    l=np.load(dest/f'full_{view}{part}.npz')
    assert np.array_equal(z['q'],l['q'])
    q,p,known,valid,mem=z['q'],z['p'],z['known'],z['valid'],z['x']
    s,raw=l['s'],l['raw']
    x=mem.copy()
    x[:,:,0]=(x[:,:,0]+6)/3
    x[:,:,1:3]*=10
    x[:,:,3:6]*=3
    x[:,:,6]=(x[:,:,6]-5)/2
    x[:,:,7]=np.log1p(x[:,:,7].clip(0))
    # No raw right-hand dates, identifiers, target membership, or feedback from other requests.
    mean=raw[:,:K].mean(1,keepdims=True)
    sd=raw[:,:K].std(1,keepdims=True).clip(.0001)
    rel=((raw-mean)/sd).clip(-8,8)
    tail=np.partition(s[:,:K],-10,axis=1)[:,-10,None]
    m=s-tail
    k=known.astype('f')
    v=np.concatenate([np.stack([m/3,m.clip(0,10)/3,k,m*k/3,m.clip(0,10)*k/3],2),rel,rel*k[:,:,None],
                     x*k[:,:,None],(m*x[:,:,0]*k/6)[:,:,None]],2)
    return q,p,known,valid,s,v

def estimate(q,p,k,ok,s,x,g):
    # Proper conditional choice on natural candidates. Never inject missing positives.
    event=(p==g[q,None])&ok
    valid=event.any(1)
    x=x[valid].astype('d')
    y=event[valid]
    b=np.where(ok[valid],s[valid],-1e5).astype('d')
    def objective(w):
        logits=b+x@w
        return (logsumexp(logits,1).sum()-logits[y].sum()+6*w@w,
               np.einsum('ij,ijk->k',softmax(logits,1)-y,x)+12*w)
    opt=minimize(objective,np.zeros(x.shape[2]),jac=True,method='L-BFGS-B')
    assert opt.success and np.isfinite(opt.x).all()
    return opt.x

def run():
    if (D/'panel.npz').exists():return
    more()
    start=time.perf_counter()
    g,f,tr,b,h=design()
    models=[]
    for j in range(8):
        fit=[array(v,j) for v in VIEWS]
        w=estimate(*[np.concatenate(pair,axis=0) for pair in zip(*fit)],g)
        models.append(w)
    cols=[]
    for v in VIEWS:
        blocks=[]
        for j in range(10):
            q,p,k,valid,s,x=array(v,j)
            # Each target gets one matching half-judge, even at inference.
            role=(np.full(len(q),j^1) if j<8 else 2*b[q]+np.random.default_rng(SEED+803+j).permutation(len(q))%2)
            assert not np.any(role==h[q])
            assert (role//2==b[q]).all()
            z=s+np.einsum('nij,nj->ni',x,np.stack(models)[role])
            z[~valid]=-1.e6
            sel=(-z).argsort(1,kind='stable')[:,:K]
            get=lambda a:np.take_along_axis(a,sel,1)
            assert get(valid).all() and (np.diff(np.sort(get(p),1),axis=1)>0).all()
            blocks.append((q,get(p),get(k),get(z).astype('f'),get(s),role))
        view=[np.concatenate(z) for z in zip(*blocks)]
        order=view[0].argsort()
        cols.append([x[order] for x in view])
    rows,p,k,s,cold,role=[np.concatenate(col) for col in zip(*cols)]
    assert np.array_equal(rows,np.tile(np.flatnonzero(f>0),2))
    save('panel',rows=rows,p=p,k=k,s=s,cold=cold,role=role,w=np.stack(models),secs=time.perf_counter()-start)
    print('frozen',len(rows),sha(D/'panel.npz')[:10])
if __name__=='__main__':
    with threadpool_limits(3):run()

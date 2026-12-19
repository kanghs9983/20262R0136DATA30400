"""Official full-query v612 and v618. Reuse the stored v1 and paired vectors."""
import numpy as np
import torch
from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from official_649_origin import ROOT,T,DIR,inputs,ready,save
from local_mistake_transfer import bank,project
from official_571_gpu import read
from recovery_pairs import dots,gather
from local_postings import OUT as L,field

@torch.inference_mode()
def pool(q,vec,doc):
    path=T/'pool.npz'
    if not path.exists():
        device='cuda' if torch.cuda.is_available() else 'cpu'
        d=(field('title')+.65*field('store')+.45*field('body')).T.tocsr()
        l=np.load(L/'layout.npz')
        wt=(np.log(50001/(l['df']+.5))*(1-.60*l['meta'][:,0])).astype('f')
        rev=sparse.load_npz(DIR/'reviews.npz').astype('f')
        x=sum(rev[i::5] for i in range(5)).tocsr()
        assert x.shape[0]==len(q) and (x!=sparse.load_npz(DIR/'counts.npz')).nnz==0
        x.data[:]=np.sqrt(x.data)*wt[x.indices]
        v=torch.from_numpy(vec[:,0]).to(device)
        y=torch.from_numpy(doc).to(device)
        pools=[];scores=[]
        for i in range(0,len(q),96):
            sl=slice(i,i+96)
            den=v[sl]@y.T
            lex=torch.from_numpy((x[sl]@d).toarray()).to(device)
            blend=den+.25*lex/lex.amax(1,keepdim=True).clamp(min=1.)
            for t in (den,lex):blend.scatter_(1,t.topk(100,1).indices,2.)
            p=blend.topk(300,1).indices
            pools.append(p.int().cpu().numpy())
            scores.append(torch.stack((den.gather(1,p),lex.gather(1,p)),2).cpu().numpy())
        save(path,qids=q,p=np.vstack(pools),s=np.vstack(scores))
    z=np.load(path)
    assert np.array_equal(z['qids'],q)
    return z['p'],z['s']

def run():
    ids,p,k=inputs()
    path=T/'drift.npz'
    panel=T/'panel.npz'
    if ready(path,ids,p) and panel.exists():return
    g,_,r,_,d=bank()
    assert k[g].all()
    f=np.load(ROOT/'v601_contrast/bank4.npz')
    assert np.array_equal(f['tr'],np.arange(len(g)))
    a=normalize(read('query',len(ids))-f['center'])
    if not ready(path,ids,p):
        train=normalize(r-f['center'])
        vec=project(a,train,[np.zeros_like(train),f['err']])[1]
        assert np.max(abs((vec*a).sum(1)))<1.e-4
        score=np.zeros(p.shape,'f')
        rows,col=np.where(~k[p])
        for i in range(0,len(rows),4096):
            sl=slice(i,i+4096)
            score[rows[sl],col[sl]]=24*np.einsum('ij,ij->i',vec[rows[sl]],d[p[rows[sl],col[sl]]])
        assert np.isfinite(score).all()
        save(path,qids=ids,p=p,x=score,vector=vec)
    vec=np.load(path)['vector']
    print('drift ready',len(ids),flush=True)
    z=np.load(DIR/'vectors.npz')
    assert np.array_equal(z['qids'],ids)
    v=z['q'].astype('f')
    doc=np.load(ROOT/'v271_views/vectors4.npz')['docs'].astype('f')
    p0,s=pool(ids,v,doc)
    print('pool ready',p0.shape,flush=True)
    M=np.mean([np.load(ROOT/f'v527_large/metric{j}.npz')['M'] for j in range(4)],0)
    bias=np.sum((d@M)*d,1)
    dense=dots(np.stack([a,a@M],1),d,p0)
    metric=dense[:,:,1]-.5*bias[p0]
    base=24*metric+8*s[:,:,0]+1.5*np.log1p(s[:,:,1])
    eligible=np.ones(50000,bool);eligible[g]=False
    order=np.argsort(-np.where(eligible[p0],base,-np.inf),axis=1,kind='stable')[:,:48]
    b=gather(p0,order)
    assert eligible[b].all() and (np.diff(np.sort(b,axis=1),axis=1)>0).all()
    views=dots(v,doc,b)
    np.testing.assert_allclose(views[:,:,0],gather(s,order)[:,:,0],atol=.002)
    residual=24*dots(vec[:,None,:],d,b)[:,:,0]
    raw=np.stack([24*gather(metric,order),24*gather(dense[:,:,0],order),
                  8*views[:,:,0],np.log1p(gather(s,order)[:,:,1]),residual],axis=2)
    assert np.isfinite(raw).all()
    coarse=np.rint(np.clip((raw-raw.mean(1,keepdims=True))*np.array([6,12,20,30,18]),-127,127)).astype('i1')
    save(panel,qids=ids,p=b,coarse=coarse)
    print('panel ready',b.shape,flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):run()

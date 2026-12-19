"""Only send the finite distributions under the hypothesis all ten offers
are false matches. Do not send which assignments were observed, source
products, labels, dates, learned parameters, identifiers or split membership."""
import os,math,time
import numpy as np
import torch
from partition_train import D,MAP,MODEL,PRIOR,GPU,sha,recover,design,folds,leaders,Locator,checkpoint,save,commit,threadpool_limits
from ownership_inner import NEST,path
from marginal_panel import file,checkpoint as temperature
from partition_select import OUT as FIXED

PUBLIC=D/'null_distributions.npy'
JOIN=D/'null_map.npz'
BACK=D/'null_order.npz'

def proof():return [sha(z) for z in [MODEL,PRIOR,NEST,MAP,GPU,FIXED,file('race'),file('link')]]
def restore(i,j):
    if j>=0:
        ref=np.load(NEST)
        idx=i*3+j-int(j>i)
        name=path(i,j)
        assert sha(name)==ref['files'][idx]
    else:
        ref=np.load(MODEL)
        name=checkpoint(i,'directed')
        assert sha(name)==ref['weights'][2*i+1]
    model=Locator('directed').cuda()
    params=torch.load(name,weights_only=True,map_location='cuda')
    model.load_state_dict(params['weights'])
    return model.eval()

@torch.inference_mode()
def scenarios(x,c,ix,d,fold,mu,observed,rng):
    out=np.empty((*ix.shape,2,10),'f2')
    for i in np.unique(d):
        for j in np.unique(fold[d==i]):
            m=restore(int(i),int(j))
            rows=np.flatnonzero((d==i)&(fold==j))
            for start in range(0,len(rows),256):
                r=rows[start:start+256]
                z=torch.as_tensor(ix[r],device='cuda',dtype=torch.long)
                cost=m.costs(x[z])
                delta=m.strength.sigmoid()*(cost-math.log(10))
                np.testing.assert_allclose(delta.gather(-1,c[z,None]).squeeze(-1).cpu().numpy(),
                                           observed[r],atol=2.e-5,rtol=2.e-5)
                # Assignment order erased. Alternative values and their
                # probabilities are paired under each false purchase.
                out[r,:,0,:]=delta.cpu().numpy()+mu[r,:,None]
                out[r,:,1,:]=cost.cpu().numpy()
    order=out[:,:,1,:].argsort(-1)
    out=np.take_along_axis(out,order[:,:,None,:],3)
    return np.take_along_axis(out,rng.random(ix.shape).argsort(1)[:,:,None,None],1)

def build():
    t=time.perf_counter()
    if JOIN.exists():
        assert np.load(JOIN)['proof'].tolist()==proof() and np.load(JOIN)['packet']==sha(PUBLIC)
        return
    assert not PUBLIC.exists()
    a,x,c=recover()
    g,_,tr,b,_=design()
    v=np.load(MODEL)
    old=np.load(PRIOR)
    inp=np.load(NEST)
    tmp=np.array([np.load(temperature(i))['temp'].item() for i in range(4)])
    bank={};pieces=[]
    rng=np.random.default_rng()
    for n,q,p,k,s in folds():
        assert np.array_equal(q,a[n+'_row'])
        if n.isnumeric():
            d=np.full_like(q,int(n)); fold=b[q]
            ix=a[n+'_at']
            mu=np.take_along_axis(s,leaders(p,k,s),1).astype(float)
            obs=inp[n]
        else:
            d=b[q];fold=np.full(len(q),-1)
            ix=a[n+'_at'][:,10:]
            mu=old[n+'_first'].astype(float)*tmp[d,None]+np.load(file(n))['wx']
            obs=v[n][-1]
        assert mu.shape==obs.shape and (np.diff(mu,axis=1)<.0001).all()
        mu=mu-mu[:,:1]
        pieces.append(scenarios(x,c,ix,d,fold,mu,obs,rng))
        bank[n+'_old']=mu
        bank[n+'_shock']=obs
    rows=np.concatenate(pieces)
    assert rows.shape[1:]==(10,2,10) and np.isfinite(rows).all()
    order=rng.permutation(len(rows))
    np.save(PUBLIC,rows[order],allow_pickle=False)
    save(JOIN,**bank,packet=sha(PUBLIC),restore=order.argsort(),proof=proof(),
         seconds=time.perf_counter()-t,commit=commit())
    print('ready for T4',sha(PUBLIC)[:16],rows.shape,flush=True)
if __name__=='__main__':
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.set_num_threads(2)
    with threadpool_limits(2):build()

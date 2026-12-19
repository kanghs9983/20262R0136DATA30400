"""Rebuild the two temporal scores not persisted in the v379 evidence shards."""
import numpy as np,time,torch,lightgbm as lgb
from threadpoolctl import threadpool_limits
from transport_evidence import OUT as OLD,NEIGH,TRACE,DATE,N,features,fields,contrast,clocks
from release_clock import load,ROOT

OUT=ROOT/'v401_official'
OUT.mkdir(exist_ok=True)
@torch.inference_mode()
def score():
    torch.set_num_threads(2)
    t=time.perf_counter()
    put=lambda x:torch.as_tensor(x,device='cuda')
    z=np.load(OLD/'events.npz')
    ids=z['qids']
    signals=put(z['signal']);fit=torch.arange(N,device='cuda')
    nn=put(np.load(NEIGH/'store4.npz')['neighbors'].astype('int64'))
    link=(nn,put(z['weight']),None)
    model=lgb.Booster(model_file=str(NEIGH/'v355_store.txt'))
    era=np.load(NEIGH/'era.npz')['ll']
    lex=np.load(TRACE/'residual.npz')['ll']
    w=np.load(TRACE/'conditional.npz')['theta']
    folder=OUT/'time'
    folder.mkdir(exist_ok=True)
    for i in range(0,len(ids),384):
        dst=folder/f'{i:05d}.npz'
        if dst.exists():continue
        sl=slice(i,i+384)
        data=load(OLD/'features'/dst.name,ids[sl])
        previous=load(OLD/'evidence'/dst.name,ids[sl])
        ix=np.r_[0:64,117:165]
        pool=data['pool'][:,ix]
        assert np.array_equal(pool,previous['pool'])
        x=fields(data,True)[:,ix]
        dates=torch.cat([features(put(a.astype('int64')),put(q),link,signals,fit)[:,:,DATE]
              for a,q in zip(np.array_split(pool,6),np.array_split(z['query'][sl],6)) if len(q)]).cpu().numpy()
        on,off=contrast(model,x,dates)
        a,b=clocks(era,lex,z['bucket'][:,sl],pool)
        control=a*w[0]+b*w[1]+(on-off)*w[2]
        np.testing.assert_allclose(control[:,:64],previous['complete'][:,:64],atol=1e-6)
        np.savez(dst,qids=ids[sl],p=pool,on=on,gap=on-off)
        if (i//384)%10==0:print('time',i,round(time.perf_counter()-t,1),flush=True)
    print('complete',len(ids),round(time.perf_counter()-t,1))
if __name__=='__main__':
    with threadpool_limits(3):score()

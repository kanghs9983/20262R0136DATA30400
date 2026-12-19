"""Complete the 112-way choice and clock increments on official query batches."""
import time
import numpy as np
import torch
import lightgbm as lgb
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from transport_events import OUT,NEIGH,TRACE,N,DATE,features
from export_fragments import OUT as ORIGINAL
from fusion_benchmark import DIR
from conditional_slate_net import SetExpert
from fit_depth import fields
from paired_calendar import contrast
from choice_fusion import lookup
from local_postings import DEV

def load_net():
    model=SetExpert().cuda().eval()
    model.load_state_dict(torch.load(DIR/'set_expert.pt',map_location='cuda',weights_only=True))
    scale=np.load(DIR/'slate_net.npz')
    def net(edges,sim):
        def norm(x,key):
            f=(x.astype('f')-scale[key+'mean'])/scale[key+'sd']
            return torch.as_tensor(f.clip(-6,6).astype('f2'),device='cuda')
        a,b=norm(edges,'edge'),norm(sim[:,:,:2],'doc')
        return torch.cat([model(i.float(),j.float()) for i,j in zip(a.split(128),b.split(128))]).cpu().numpy()
    chk=np.load(DIR/'interaction.npz')
    val=net(chk['x'][-64:],chk['sim'][-64:])
    diff=np.abs(val-scale['delta'][-64:])
    assert diff.mean()<.001
    print('set expert MAE',float(diff.mean()),flush=True)
    return net

def clocks(era,lex,bins,p):
    def evidence(ll):
        return np.mean([s[p,y[:,None]] for s,y in zip(ll,bins)],0)
    return evidence(era),evidence(lex)

def wait_for(file):
    for _ in range(1200):
        if file.is_file():
            try:
                with np.load(file) as z:return dict(z)
            except (OSError,EOFError,ValueError):pass
            except Exception as err:
                if err.__class__.__name__!='BadZipFile':raise
        time.sleep(1)
    raise TimeoutError(file.name)

@torch.inference_mode()
def run():
    dst=OUT/'evidence';dst.mkdir(exist_ok=True,parents=True)
    t=time.perf_counter()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    put=lambda x:torch.as_tensor(x,device='cuda')
    net=load_net()
    model=lgb.Booster(model_file=str(DIR/'depth/late.txt'))
    event=lgb.Booster(model_file=str(NEIGH/'v355_store.txt'))
    era=np.load(NEIGH/'era.npz')['ll']
    lex=np.load(TRACE/'residual.npz')['ll']
    w=np.load(TRACE/'conditional.npz')['theta']
    w0=np.load(NEIGH/'era_rank.npz')['w'][DEV:]
    assert np.ptp(w0)==0
    z=wait_for(OUT/'events.npz')
    nn=put(np.load(NEIGH/'store4.npz')['neighbors'].astype('int64'))
    link=(nn,put(z['weight']),None)
    signals=put(z['signal'])
    fit=torch.arange(N,device='cuda')
    beta=np.load(DIR/'depth/conditional.npz')['weights']
    for i in range(0,len(z['qids']),384):
        f=dst/f'{i:05d}.npz'
        if f.exists():continue
        sl=slice(i,i+384)
        d=wait_for(OUT/'features'/f.name)
        old=np.load(ORIGINAL/'pairs'/f.name)
        ids=z['qids'][sl];p=d['pool']
        assert np.array_equal(ids,d['qids']) and np.array_equal(ids,old['qids'])
        assert np.array_equal(p[:,:117],old['pool'])
        x=fields(d,True)
        feat=torch.cat([features(put(doc.astype('int64')),put(q),link,signals,fit)[:,:,DATE]
                 for doc,q in zip(np.array_split(p,6),np.array_split(z['query'][sl],6))]).cpu().numpy()
        on,off=contrast(event,x,feat)
        dx=on-off
        aa,bb=clocks(era,lex,z['bucket'][:,sl],p)
        pool=np.column_stack([p[:,:64],p[:,117:]])
        gap=np.column_stack([dx[:,:64],dx[:,117:]])
        seen=lookup(p[:,64:117],pool,gap)
        full=np.where(np.isfinite(seen),seen,dx[:,64:117])
        simple=aa[:,:117]*w0[0]
        other=aa[:,:117]*w[0]+bb[:,:117]*w[1]
        final=other[:,64:]+np.nan_to_num(seen)*w[2]
        entire=other+np.column_stack([dx[:,:64],full])*w[2]
        extra=x[:,117:]
        wide=model.predict(extra.reshape(-1,extra.shape[2]),raw_score=True,num_threads=3).reshape(len(p),48)
        deep=old['late112'][:,:64]
        a,b=old['control64'][:,:64],old['late64'][:,:64]
        s=np.stack([a,b-a,net(d['x'][:,:64],d['sim'][:,:64]),deep],2)@beta
        scores=np.column_stack([s-logsumexp(s,1,keepdims=True)+logsumexp(deep,1,keepdims=True),wide])
        assert np.isfinite(scores).all() and np.isfinite(simple).all() and np.isfinite(entire).all()
        np.savez(f,qids=ids,pool=pool,score=scores,simple=simple,finish=final,complete=entire)
        if i//384%8==0:print('clocks',i,round(time.perf_counter()-t,1),flush=True)
    print('scored',len(z['qids']),round(time.perf_counter()-t,1))
if __name__=='__main__':
    with threadpool_limits(3):run()

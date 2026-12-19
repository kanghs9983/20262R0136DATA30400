"""Compare models on held training products first. No historical evaluation."""
import json
import numpy as np
from lifecycle_fit import D,R,ARMS,design,W,load,sha,save,run,threadpool_limits,torch
from bridge_eval import assess
from bridge_fit import BASE

REPLAY='python lifecycle_fields.py && python lifecycle_fit.py && python lifecycle_decision.py'

def reconstruct(stage):
    g,f,tr,b,h=design()
    slate=np.load(R/f'domain_bridge/slate_{stage}.npz')
    q=slate['q']
    x=dict(np.load(BASE/'panel.npz'))
    ii=np.flatnonzero(np.isin(x['rows'],q))
    assert np.array_equal(q,x['rows'][ii]) and sha(BASE/'panel.npz')==slate['panel']
    pos,k,s=[x[a][ii] for a in ('p','k','s')]
    scores=np.full((3,len(q),W),np.nan,'f')
    orders=range(4) if stage=='train' else [4]
    peak=elapsed=0.
    density=np.empty((len(q),W,3),'f')
    for i in orders:
        for j,name in enumerate(ARMS):
            z=np.load(D/f'{name}{i}.npz')
            assert sha(D/f'{name}{i}.pt')==z['checkpoint']
            assert not np.isin(g[z['train']],g[z['q']]).any()
            assert not np.isin(g[z['event_source']],g[z['q']]).any()
            assert np.array_equal(np.unique(z['event_source']),tr[b[tr]!=i])
            assert (f[z['q']]==3).all() if i==4 else (b[z['q']]==i).all()
            for dst,sub in zip(np.split(np.arange(len(q)),2),np.split(np.arange(len(z['q'])),2)):
                idx=dst[np.searchsorted(q[dst],z['q'][sub])]
                assert np.array_equal(q[idx],z['q'][sub])
                assert np.isnan(scores[j+1,idx]).all()
                if j==0:scores[0,idx]=z['base'][sub]
                else:
                    np.testing.assert_array_equal(scores[0,idx],z['base'][sub])
                    density[idx]=z['ll'][sub]
                scores[j+1,idx]=z['score'][sub]
            elapsed+=float(z['seconds']+z['infer'])
            peak=max(peak,float(z['peak']))
    assert np.isfinite(scores).all()
    assert np.array_equal(np.take_along_axis(pos[:,:W],np.argsort(-scores[0],1,kind='stable'),1),slate['p'][:,:W])
    return (q,pos,k,s),scores,density,elapsed,peak

def paired(stage):
    path=D/f'{stage}.json'
    if path.exists():return json.loads(path.read_bytes())
    items,scores,density,elapsed,peak=reconstruct(stage)
    q,pos,k,s=items
    # All methods see the same 64 candidates. Compare against the REAL previous top ten.
    idx=np.argsort(-scores[0],1,kind='stable')
    swap=lambda x:np.take_along_axis(x[:,:W],idx,1)
    p=np.c_[swap(pos),pos[:,W:]]
    known=np.c_[swap(k),k[:,W:]]
    z=np.stack([swap(t) for t in scores])
    names=['decoder',*ARMS]
    result,_=assess('life_'+stage,(q,p,known,s),z,names,elapsed,peak,REPLAY)
    # Diagnose contributions on comparable unindexed hard positives, without fitting cutoffs.
    g=design()[0][q]
    event=(p[:,:W]==g[:,None])
    y=event.argmax(1)
    a=np.arange(len(q))
    target=known[a,y]
    ll=np.take_along_axis(density,idx[:,:,None],1)
    sep=ll[a,y]-ll[:,9]
    for v,ix in zip(('main','alternate'),np.split(a,2)):
        use=ix[(~target[ix])&(y[ix]>=20)&(y[ix]<50)]
        result[v]['mid_logp_advantage']=sep[use].mean(0).tolist()
        result[v]['mid_favors_correct']=(sep[use].sum(1)>0).mean().item()
    # No fallback to an easier reference. Freeze both-view and paired-product criteria.
    diff=result['intervals']['joint']
    result['advance']=bool(min(diff[a][0] for a in names[:2])>0 and all(
        result[v]['joint']['net']>max(result[v]['shuffled']['net'],0)
        and result[v]['joint']['net_cold_warm_absent'][0]>0 for v in ('main','alternate')))
    print(stage,'joint intervals',diff,'advance',result['advance'],flush=True)
    if result['advance']:
        out=D/f'slate_{stage}.npz'
        if not out.exists():
            order=np.argsort(-scores[-1],1,kind='stable')
            rerank=lambda t:np.take_along_axis(t[:,:W],order,1)
            save(out,q=q,p=np.c_[rerank(pos),pos[:,W:]],k=np.c_[rerank(k),k[:,W:]],
                 prior=rerank(scores[-1]),panel=sha(BASE/'panel.npz'))
    path.write_text(json.dumps(result,indent=2),encoding='utf8')
    return result

if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(2):
        if paired('train')['advance']:
            run(4)
            paired('reserve')

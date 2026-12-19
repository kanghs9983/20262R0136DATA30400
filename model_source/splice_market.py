"""Local-only inference and product-held-out calibration for SplitNet."""
import hashlib,json,time
import numpy as np
import torch
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from splice_worker import SplitNet,PAIRS
from review_splice import Evidence,T,VIEWS,N,DEV,LOCAL,ROOT,save,blocks
from verify_identity_gain import coefficients
from unindexed_test import sources
from omitted_gate import sort
from v522_benchmark import OUT,record,champion,ranks,difference

KEY='v632_origin'
CMD='python review_splice.py && python splice_market.py (requires Colab splice_worker.py weights)'

def split(x):return dict(zip(VIEWS,np.split(x,2)))

def state():
    path=T/'splitnet632.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==(T/'model.sha256').read_text().strip()
    return np.load(path,allow_pickle=False)

@torch.inference_mode()
def predict(z,block,x):
    model=SplitNet()
    params={key:torch.from_numpy(z[f'm{block}_{key}']) for key in model.state_dict()}
    model.load_state_dict(params,strict=True)
    model.eval()
    mean=torch.tensor(z[f'mean{block}'])
    scale=torch.tensor(z[f'scale{block}'])
    edges=(torch.tensor(x).float()/255-mean)/scale
    # Moving the two hidden reviews must only permute corresponding cut logits.
    perm=[4,1,0,2,3]
    order=[PAIRS.index(tuple(sorted((perm[i],perm[j])))) for i,j in PAIRS]
    a=model(edges[:64])
    b=model(edges[:64,order])
    torch.testing.assert_close(b[:,1:],a[:,1:][:,order],atol=2.e-5,rtol=1.e-5)
    return torch.cat([model(chunk) for chunk in edges.split(1024)]).numpy()

def scores(dev):
    name='dev' if dev else 'held'
    f=T/f'{name}_score.npz'
    if f.exists():return np.load(f)
    if not dev:Evidence().targets(False)
    p,k=blocks(dev)
    z=state()
    sec=0.
    result=np.zeros((*p.shape,2),'f')
    for b,v in enumerate(VIEWS):
        a=np.load(T/f'{name}_{v}.npz')
        t=time.perf_counter()
        assert np.array_equal(a['p'],np.split(p,2)[b])
        rows=a['row']+b*len(a['p'])
        cols=a['col']
        x=a['x']
        for j in range(4):
            ii=a['group']==j
            cut=predict(z,j,x[ii])
            # The intact graph has logit zero. The observed 2+3 partition
            # corresponds to edge 0 (class 1). No label at inference.
            result[rows[ii],cols[ii],0]=-cut[:,1]
            result[rows[ii],cols[ii],1]=1.
        sec+=time.perf_counter()-t+float(a['seconds'])
    assert not result[~k].any() and np.isfinite(result).all()
    save(f,x=result,p=p,seconds=sec)
    return np.load(f)

def develop():
    path=OUT/f'{KEY}.json'
    if path.exists():return json.loads(path.read_bytes())
    data=scores(True)
    controls,prior=sources()
    p=data['p'];x=data['x']
    assert np.array_equal(controls['p'],p)
    truth=np.tile(np.load(LOCAL/'layout.npz')['gold'][N:N+DEV],2)
    y=truth[:,None]==p
    fold=controls['fold']
    assert np.array_equal(fold[:DEV],fold[DEV:])
    t=time.perf_counter()
    beta=[]
    for i in range(6):
        use=fold!=i
        assert not np.intersect1d(truth[use],truth[~use]).size
        beta.append(coefficients(x,controls['bases'][i] if i<5 else controls['full'],y,use))
    beta=np.stack(beta)
    train=time.perf_counter()-t
    t=time.perf_counter()
    extra=np.einsum('ijk,ik->ij',x,beta[fold])
    before=sort(p,prior)
    after=sort(p,prior+extra)
    infer=time.perf_counter()-t
    gain=(extra*y).sum(1)-logsumexp(prior+extra,1)+logsumexp(prior,1)
    model=state()
    stats=np.stack([model[f'stats{i}'] for i in range(4)])
    detail=dict(beta=beta.tolist(),gpu='Colab T4',metrics=stats.tolist())
    for i,v in enumerate(VIEWS):
        s=slice(i*DEV,i*DEV+DEV)
        known=np.load(ROOT/f'v310_exchange/dev_{v}.npz')['known']
        ref=known[truth[s]]
        a,b=ranks(after[s],truth[s]),ranks(before[s],truth[s])
        detail[v]=dict(net=difference(a,b)['net'],known=difference(a[ref],b[ref]),
            cold=difference(a[~ref],b[~ref]),gain=float(gain[s][y[s].any(1)].mean()))
    detail['transfer']=all(detail[v]['net']>0 and detail[v]['gain']>0 for v in VIEWS)
    save(T/'dev_result.npz',beta=beta,score=prior+extra)
    print('beta',beta[-1].round(4),'log gain',[round(detail[v]['gain'],6) for v in VIEWS],
          'transfer',detail['transfer'],flush=True)
    return record(KEY,split(after),CMD,'Masked partition identification on ten review edges and one intact hypothesis',
        dict(train=float(stats[:,4].sum()+train),seconds=float(data['seconds'])+infer,peak=float(stats[:,5].max()),
             scope='four T4 fits incl diagnostic, local dev graphs, scoring and calibration'),
        detail,dev=('v553_plus_v559',split(before),fold[:DEV]))

def transfer(d):
    name='v633_origin_market'
    if not d['details']['transfer'] or (OUT/f'{name}.json').exists():return
    data=scores(False)
    from inventory_transfer import prepare,repair
    from inventory_decisions import apply_market,J
    item=prepare()
    p,k=blocks(False)
    z=np.load(J/'held.npz')
    assert all(np.array_equal(p,a['p']) for a in [z,item,data])
    t=time.perf_counter()
    beta=np.load(T/'dev_result.npz')['beta'][-1]
    signal=data['x']@beta
    assert not signal[~k].any()
    new=repair(z['score'],item['x'],k)+signal
    ids,g,a,old=champion()
    result,info=apply_market(ids,g,a,old,p,z,new)
    info['source']=KEY
    record(name,result,CMD,'SplitNet likelihood before full allocation',
        dict(train=d['timing']['train'],seconds=float(data['seconds'])+time.perf_counter()-t,
            peak=d['timing']['peak'],scope='T4 models, local held graphs, scoring and frozen market'),
        info,baseline='v586_buyer')

if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):transfer(develop())

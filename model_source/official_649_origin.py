"""Frozen v632 reference graph for v649. Only local cached official inputs."""
import hashlib,json,time
import torch
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from official_571_positions import T as PREV,DIR,ROOT,save
from review_splice import Evidence,LOCAL
from splice_market import state,predict
from splice_worker import SplitNet

T=ROOT/'v649_official'
T.mkdir(exist_ok=True)
def inputs():
    z=np.load(PREV/'positions.npz')
    q=z['qids'];p=z['p'];k=z['known']
    assert len(q)==len(np.unique(q))==19858 and p.shape==(len(q),300)
    assert k.dtype==bool and k.shape==(50000,) and 0<=p.min()<=p.max()<len(k)
    assert np.array_equal(q,np.load(DIR/'memory.npz')['qids'])
    assert np.array_equal(q,np.load(ROOT/'v586_official/predictions.npz')['qids'])
    return q,p,k

def ready(path,q,p):
    if not path.exists():return False
    with np.load(path) as a:
        assert np.array_equal(q,a['qids']) and np.array_equal(p,a['p'])
    return True

def append_test(ev,q):
    mem=np.load(DIR/'memory.npz')
    n=len(ev.g)
    assert np.array_equal(ev.g,mem['g'][:-1]) and np.array_equal(ev.h,mem['dig'][:n])
    assert np.array_equal(ev.m,mem['m'][:n]) and np.array_equal(mem['inv'][mem['g']],np.arange(n+1))
    assert np.array_equal(mem['query'],np.arange(n+1,n+1+len(q)))
    inv=mem['inv'].copy()
    inv[inv>=n]=-1  # same unavailable legacy row as v559
    ev.h=np.concatenate([ev.h,mem['dig'][n+1:]])
    ev.m=np.concatenate([ev.m,mem['m'][n+1:]])
    src=ROOT/'v235_cold_expansion/official'
    assert np.array_equal(q,np.load(src/'layout.npz')['qids'])
    check=json.loads((PREV/'small_check.json').read_bytes())
    pin=json.loads((ROOT/'v469_e5/checked_v1.json').read_bytes())
    assert check['name']==pin['small']=='intfloat/e5-small' and check['revision']==pin['small_revision']
    assert check['weights']==pin['verified_small'] and check['min_cos']>.999
    vec=[]
    for j,i in enumerate(range(0,5*len(q),5000)):
        f=src/f'e5_pilot_{i:06}.npz'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==check['digests'][j]
        vec.append(np.load(f)['value'].astype('f'))
    ev.r=np.vstack([ev.r,normalize(np.vstack(vec))])
    a=sparse.load_npz(DIR/'reviews.npz').astype('f')
    ev.length=np.r_[ev.length,np.log1p(np.diff(a.indptr)).astype('f')]
    df=np.load(LOCAL/'layout.npz')['df']
    a.data=np.log1p(a.data)*np.clip(np.log(50001/(df[a.indices]+.5)),0,12)
    ev.a=sparse.vstack([ev.a,normalize(a)],format='csr')
    ev.a.sort_indices()
    assert len(ev.r)==len(ev.length)==ev.a.shape[0]==(n+len(q))*5
    return inv

@torch.inference_mode()
def run():
    q,p,k=inputs()
    dst=T/'origin.npz'
    if ready(dst,q,p):return
    t=time.perf_counter()
    ev=Evidence()
    inv=append_test(ev,q)
    assert not ((inv>=0)&~k).any()
    models=state()
    base=np.load(ROOT/'v632_splice/dev_result.npz')['beta'][-1]
    expected=np.isfinite(np.load(PREV/'verifier.npz')['x'])
    net=[]
    for j in range(4):
        f=SplitNet()
        f.load_state_dict({a:torch.from_numpy(models[f'm{j}_{a}']) for a in f.state_dict()})
        net.append((f.eval(),torch.tensor(models[f'mean{j}']),torch.tensor(models[f'scale{j}'])))
    out=np.zeros(p.shape,'d')
    parts=T/'origin'
    parts.mkdir(exist_ok=True)
    for start in range(0,len(p),512):
        sl=slice(start,start+512)
        target=parts/f'{start}.npz'
        if not ready(target,q[sl],p[sl]):
            b=p[sl]
            rows,cols=np.where(inv[b]>=0)
            raw=np.zeros((len(rows),10,15),'u1')
            live=np.zeros(len(rows),bool)
            for i in range(0,len(rows),768):
                part=slice(i,i+768)
                raw[part],live[part]=ev.graph(rows[part]+start+len(ev.g),inv[b[rows[part],cols[part]]],'main')
            mask=np.zeros_like(b,bool);mask[rows[live],cols[live]]=True
            assert np.array_equal(mask,expected[sl])
            groups=ev.group[b[rows,cols]]
            score=np.zeros(b.shape,'d')
            for j,(model,mean,scale) in enumerate(net):
                take=np.flatnonzero(live&(groups==j))
                h=(torch.from_numpy(raw[take]).float()/255-mean)/scale
                logits=-torch.cat([model(chunk)[:,1] for chunk in h.split(1024)]).numpy()
                if start==0:
                    np.testing.assert_allclose(logits[:64],-predict(models,j,raw[take[:64]])[:,1],atol=2.e-5)
                score[rows[take],cols[take]]=logits.astype('d')*base[0]+base[1]
            assert not score[~mask].any() and np.isfinite(score).all()
            save(target,qids=q[sl],p=b,x=score)
        out[sl]=np.load(target)['x']
        if start%4096==0:print('origin',min(len(q),start+512),round(time.perf_counter()-t,1),flush=True)
    assert not out[~expected].any() and not out[~k[p]].any()
    save(dst,qids=q,p=p,x=out,seconds=time.perf_counter()-t,pairs=int(expected.sum()))
    print('origin ready',int(expected.sum()),flush=True)
if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(2):run()

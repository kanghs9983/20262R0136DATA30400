"""Test the fresh source *inside* the two frozen decision stages.
No historical prediction is a training example. Reconstruct each view on its own.
"""
import numpy as np,torch,time,json
from alignment_kernel import OUT as A,Score,inputs,train
from v401_benchmark import champion,VIEWS,OUT,record
from verify_v401 import params,apply,run_batch,replay,N,DEV,CLOCK,prepare
from fusion_benchmark import prior,DIR,ROOT
from threadpoolctl import threadpool_limits
from choice_fusion import lookup

CMD='python alignment_kernel.py && python alignment_replay.py'
OLD=ROOT/'v379_comparisons'

def slab(v,n):
    orig=np.load(DIR/'panel.npz')
    raw=np.load(DIR/'support/scores.npz')
    sl=slice(n*53,n*53+53)
    p=np.column_stack([orig['pool'][N+DEV:],raw['pool'][:,sl]])
    assert np.array_equal(p[:,64:],np.load(ROOT/f'v240_cold_capacity/{v}.npz')['items'])
    return p

def aligned(p,v):
    f=A/f'extended_{v}.npz'
    if f.exists():
        z=np.load(f)
        assert np.array_equal(p,z['p'])
        return z['x']
    t=time.perf_counter()
    z=np.load(A/f'pred_{v}_False.npz')
    x=lookup(p,z['p'],z['x'])
    missing=~np.isfinite(x)
    i,j=np.where(missing)
    # Invalid members are masked in the original policy. Never index -1.
    if len(i):
        data=inputs()
        model,_=train(data)
        assert np.all(p[missing]>=0)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            for start in range(0,len(i),768):
                s=slice(start,start+768)
                ix=torch.as_tensor(N+DEV+i[s],device='cuda')
                pp=torch.as_tensor(p[i[s],j[s],None],device='cuda')
                x[i[s],j[s]]=model(data,ix,pp)[:,0].cpu().numpy()
    assert np.isfinite(x).all()
    np.savez(f,p=p,x=x,seconds=time.perf_counter()-t)
    return x

def transfer(key,fn,method,cmd,metric):
    if (OUT/(key+'.json')).exists():return
    start=time.perf_counter()
    model=params()
    query=np.load(CLOCK/'density.npz')['query'][N+DEV:]
    experts=prepare()
    ids,g,anchor,_=champion()
    pred={};details={}
    for n,v in enumerate(VIEWS):
        p=slab(v,n)
        dx=fn(p,v)
        assert dx.shape==p.shape and np.isfinite(dx).all()
        cold=np.full_like(anchor[v],-1)
        ctrl=cold.copy()
        def capture(j,args):
            pool=args[10]['pool']
            assert np.array_equal(p[j],pool)
            d,beta,bias=model
            inc=np.einsum('ijk,ik->ij',d[pool],query[j])*beta-bias[pool]
            for extra,dest in [(0.,ctrl),(dx[j],cold)]:
                shifts=dict(args[12])
                shifts['complete']=shifts['complete']+inc+extra
                dest[j]=run_batch(*args[:12],shifts,*args[13:])['v379_early']
        replay(v,n,capture)
        assert np.array_equal(ctrl,np.load(OLD/'v399_tempered.npz')[v])
        heads=prior(v,ids)
        assert np.array_equal(apply(ctrl,v,heads,experts)[1],anchor[v])
        warm,y=apply(cold,v,heads,experts)
        assert np.array_equal(y[:,:5],anchor[v][:,:5])
        pred[v]=y
        details[v]=dict(cold_changes=int((cold!=ctrl).any(1).sum()))
        np.savez(OUT/f'{key}_{v}_stages.npz',p=p,dx=dx,cold=cold,warm=warm)
    record(key,pred,cmd,method,dict(seconds=time.perf_counter()-start,scope='cached score extension plus exact control and replay',
                 train=metric['train_seconds'],peak=metric.get('gpu_peak_mib')),details)
def run():
    torch.set_num_threads(3)
    z=json.loads((OUT/'v408_alignment.json').read_text())
    assert z['transfer']
    transfer('v410_align_inside',lambda p,v:aligned(p,v)*z['beta'][0],
             'Catalog spectral alignment before v401 cold choices',CMD,z['rows'][0])
if __name__=='__main__':
    with threadpool_limits(3):run()

"""Score previously unseen semantic nominees with the frozen v458 reader.
The three retrieval lists and the current ten are chosen without gold.
Across views only duplicate pointwise calculations are shared.
"""
import hashlib,time
import numpy as np
import torch
from conditional_passages import OUT as CACHE,Reader,data,gpu,pace
from setwise_train import restore
from fit_large_local import battery_wait
from large_views import U,dump
from v522_benchmark import ROOT,OUT,FOLDER,N,DEV,VIEWS
T=ROOT/'v546_pairs'
T.mkdir(exist_ok=True)
SHA='0f93c1b347eff44af1a718d86bd8da4697dd2673429bd63411260e379808534c'

def nominations():
    arms=[FOLDER/'v528_impostor.npz',U/'v529_witness.npz',U/'v530_catalog.npz']
    x=[np.load(f)['p'][:,:10] for f in arms]
    a=np.load(OUT/'v522_odds.npz')
    b=np.load(OUT/'v484_joint.npz')['rank']
    y=[np.vstack([p[:,:10],a[v][:,:10]]) for p,v in zip(np.split(b,2),VIEWS)]
    pool=np.column_stack(x+y)
    assert pool.shape==(DEV+4000,50) and 0<=pool.min()<=pool.max()<50000
    return pool

def cached():
    files=[f for name in ['development','historical_v435'] for f in (CACHE/name).glob('[0-9]*.npz')]
    ids,x=[np.concatenate([np.load(f)[k] for f in files]) for k in ('ids','x')]
    assert len(ids)==len(np.unique(ids))==22859+118617
    return ids,x

@torch.inference_mode()
def run():
    path=T/'evidence.npz'
    if path.exists():return
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    pool=nominations()
    keys=np.arange(N,N+len(pool),dtype=np.int64)[:,None]*50000+pool
    ids,x=cached()
    todo=np.setdiff1d(keys,ids)
    print('unique new pairs',len(todo),flush=True)
    check=CACHE/'done.pt'
    with check.open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024**2),b''):h.update(chunk)
    assert h.hexdigest()==SHA
    battery_wait()
    model=Reader()
    restore(model,torch.load(check,weights_only=True,map_location='cpu'))
    model.eval()
    d=data()
    scores=[];elapsed=0.;peak=0.
    for j in range(0,len(todo),4096):
        sl=todo[j:j+4096]
        tmp=T/f'chunk{j}.npz'
        if not tmp.exists():
            battery_wait()
            t=time.perf_counter()
            out=[]
            with torch.autocast('cuda',dtype=torch.float16):
                for a in range(0,len(sl),24):
                    b=sl[a:a+24]
                    out.append(model(d,gpu(b//50000),gpu(b[:,None]%50000)).cpu().numpy()[:,0])
            val=np.concatenate(out)
            assert np.isfinite(val).all()
            dump(tmp,ids=sl,x=val,seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20)
            pace()
        z=np.load(tmp)
        assert np.array_equal(z['ids'],sl)
        scores.append(z['x']);elapsed+=float(z['seconds']);peak=max(peak,float(z['peak']))
        print('reader',j+len(sl),'of',len(todo),round(elapsed,1),flush=True)
    allkeys=np.r_[ids,todo]
    values=np.concatenate([x,*scores])
    order=np.argsort(allkeys)
    ix=order[np.searchsorted(allkeys[order],keys)]
    assert np.array_equal(allkeys[ix],keys)
    dump(path,p=pool,logit=values[ix],seconds=elapsed,peak=peak,added=len(todo),checkpoint=SHA)
if __name__=='__main__':run()

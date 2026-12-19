"""v350. Paired availability intervention in one classifier. Each training
list contributes half its mass with peer dates and half without. The same fitted
trees score both views, avoiding differences from separate fits of the text part.
"""
import time,json
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from blocked_neighbors import OUT,LOCAL,DEPTH,DIR,N,H,DATE,depth_pool
from blocked_ledger import record
from deep_neighbors import features

CMD='python paired_calendar.py'

def train(x,events,y,path,timing=OUT/'v350.time'):
    # Interleave by query, keeping the same order for every item.
    start=time.perf_counter()
    width=x.shape[2]+len(DATE)
    a=np.empty((len(y),2,y.shape[1],width),dtype='f')
    a[:,:,:,:x.shape[2]]=x[:len(y),None]
    a[:,0,:,x.shape[2]:]=np.nan
    a[:,1,:,x.shape[2]:]=events[:len(y)]
    label=np.repeat(y,2,axis=0).ravel()
    flat=a.reshape(-1,width)
    m=lgb.LGBMClassifier(n_estimators=145,num_leaves=31,learning_rate=.07,max_bin=127,
                        min_child_samples=200,reg_lambda=6,random_state=304289,n_jobs=6,
                        force_col_wise=True,verbosity=-1)
    m.fit(flat,label,sample_weight=np.full(len(label),.5,dtype='f'))
    elapsed=time.perf_counter()-start
    m.booster_.save_model(str(path))
    timing.write_text(str(elapsed))

def contrast(model,x,history):
    def score(arr):
        return model.predict(arr.reshape(-1,arr.shape[-1]),raw_score=True,num_threads=5).reshape(arr.shape[:2])
    joint=np.concatenate([x,history],2)
    on=score(joint)
    joint[:,:,x.shape[2]:]=np.nan
    off=score(joint)
    assert np.isfinite(off).all() and np.isfinite(on).all()
    return on,off

def run():
    start=time.perf_counter()
    p=depth_pool()
    labels=np.load(LOCAL/'layout.npz')['gold']
    y=p[:N]==labels[:N,None]
    x=features()
    dates=np.full((*p.shape,len(DATE)),np.nan,'f')
    peak=0.
    for k in range(5):
        a=np.load(OUT/f'deep{k}.npz')
        assert np.array_equal(a['p'],p[a['q']])
        dates[a['q']]=a['x'][:,:,DATE]
        peak=max(peak,float(a['peak']))
    assert np.isfinite(dates).all()
    prep=time.perf_counter()-start
    path=OUT/'v350_paired.txt'
    if not path.exists():train(x,dates,y,path)
    m=lgb.Booster(model_file=str(path))
    t=time.perf_counter()
    on,off=contrast(m,x[N:],dates[N:])
    sec=time.perf_counter()-t
    elapsed=float((OUT/'v350.time').read_text())
    values=dict(train=elapsed,seconds=sec,peak=peak,preparation=prep,scope='both date conditions on dev and history')
    def order(s):return np.take_along_axis(p[N:],np.argsort(-s,1,kind='stable'),1)
    pred=order(on)
    ref=order(off)
    old=order(np.load(DEPTH/'late.npz')['score'])
    np.savez(OUT/'paired.npz',on=on,off=off,pool=p[N:],rank=pred,masked=ref)
    for key,ranking,base,control in [('v350_masked',ref,old,'v304_late'),
                                     ('v350_dates',pred,ref,'v350_masked')]:
        for part,q in [('development',np.arange(N,H)),('historical',np.arange(H,len(labels)))]:
            record(key,q,ranking[q-N],base[q-N],control,CMD,values,
                   'Paired 112-candidate calendar intervention '+key,part)

if __name__=='__main__':
    with threadpool_limits(5):run()

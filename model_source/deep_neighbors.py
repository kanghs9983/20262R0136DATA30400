"""Train with blocked peer evidence in the same model as text interactions.
Comparand is the archived full 112-candidate task-only v304 classifier.
"""
import time,json
import numpy as np
import lightgbm as lgb
from threadpoolctl import threadpool_limits
from blocked_neighbors import OUT,DEPTH,DIR,LOCAL,depth_pool,N,H
from fit_depth import block,fields
from blocked_ledger import record

CMD='python blocked_neighbors.py && python deep_neighbors.py'

def read_booster():
    file=OUT/'v349_joint.txt'
    return lgb.Booster(model_file=str(file))

def features():
    a=np.load(DIR/'panel.npz')
    i=np.load(DIR/'interaction.npz')
    orig=block(np.load(DIR/'literal.npz')['x'],a['positions'],i['sim'],i['x'])
    extra=fields(np.load(DEPTH/'samples.npz'),True)
    return np.concatenate([orig,extra],1).astype('f',copy=False)

def main():
    start=time.perf_counter()
    pool=depth_pool()
    g=np.load(LOCAL/'layout.npz')['gold']
    assert len(g)==len(pool)==len(np.unique(g))
    old=np.load(DEPTH/'late.npz')
    base=old['score']
    assert np.array_equal(old['pool'],pool[N:])
    peers=np.empty((*pool.shape,20),'f')
    seen=np.zeros(len(pool),int)
    peak=0.
    for k in range(5):
        cache=np.load(OUT/f'deep{k}.npz')
        q=cache['q']
        assert np.array_equal(cache['p'],pool[q])
        assert not np.intersect1d(g[q],g[cache['r']]).size
        peers[q]=cache['x']
        seen[q]+=1
        peak=max(float(cache['peak']),peak)
    assert np.all(seen==1) and np.isfinite(peers).all()
    x=features()
    ref=lgb.Booster(model_file=str(DEPTH/'late.txt'))
    assert ref.num_feature()==x.shape[2]
    # Spot-check feature ordering against both saved partitions.
    probe=np.arange(0,len(base),29)
    original=ref.predict(x[N+probe].reshape(-1,x.shape[2]),raw_score=True,num_threads=5)
    np.testing.assert_allclose(original.reshape(-1,112),base[probe],atol=1e-6)
    width=x.shape[2]
    y=pool[:N]==g[:N,None]
    all_x=np.concatenate([x,peers],2)
    del x
    prep=time.perf_counter()-start
    print('matched 112, text columns',width,'fit rows',len(y),'preparation',round(prep,1),flush=True)
    file=OUT/'v349_joint.txt'
    if not file.exists():
        t=time.perf_counter()
        m=lgb.LGBMClassifier(n_estimators=145,num_leaves=31,learning_rate=.07,max_bin=127,
            min_child_samples=100,reg_lambda=6,random_state=304289,n_jobs=6,
            force_col_wise=True,verbosity=-1)
        m.fit(all_x[:N].reshape(-1,all_x.shape[2]),y.ravel())
        train=time.perf_counter()-t
        m.booster_.save_model(str(file))
        (OUT/'v349.time').write_text(str(train))
        del m
    net=read_booster()
    t=time.perf_counter()
    u=all_x[N:]
    s=net.predict(u.reshape(-1,u.shape[2]),raw_score=True,num_threads=6).reshape(base.shape)
    sec=time.perf_counter()-t
    times=dict(train=float((OUT/'v349.time').read_text()),seconds=sec,preparation=prep,peak=peak,
               scope='800 and 4000 together, cached panels')
    def order(score):
        return np.take_along_axis(pool[N:],np.argsort(-score,1,kind='stable'),1)
    pred=order(s)
    prev=order(base)
    gain=net.feature_importance('gain')
    info=dict(peer_gain=gain[width:].tolist(),total_gain=float(gain.sum()),text_cols=width)
    np.savez(OUT/'joint.npz',score=s,rank=pred,control=prev,pool=pool[N:])
    for mode,q in [('development',np.arange(N,H)),('historical',np.arange(H,len(g)))]:
        ix=q-N
        record('v349_joint',q,pred[ix],prev[ix],'v304_late',CMD,times,
               '112 natural candidates with blocked peer histories during training',mode,info)

if __name__=='__main__':
    with threadpool_limits(5):main()

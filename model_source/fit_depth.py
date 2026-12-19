"""Matched control and token evidence on the same 112 naturally nominated items."""
import time
from pathlib import Path
import numpy as np
import lightgbm as lgb
from fusion_benchmark import DIR,LOCAL
from local_postings import N,DEV

OUT=DIR/'depth'
def block(lit,pos,s,edge):
    parts=[lit,np.log1p(pos).astype('f'),s[:,:,2:].astype('f')]
    if edge is not None:
        e=edge.astype('f')
        parts.extend((s[:,:,:2].astype('f'),e.min(2),e.mean(2),e.max(2),e.std(2)))
    return np.concatenate(parts,2)

def fields(z,late):
    return block(z['literal'],z['positions'],z['sim'],z['x'] if late else None)

def train():
    z=np.load(OUT/'samples.npz')
    ref=np.load(DIR/'panel.npz')
    align=np.load(DIR/'interaction.npz')
    bridge=np.load(DIR/'support/bridge.npz')
    p=np.column_stack([ref['pool'],z['pool']])
    gold=np.load(LOCAL/'layout.npz')['gold'][:N]
    target=(p[:N]==gold[:,None])
    assert (target.sum(1)<=1).all() and len(np.unique(gold))==N
    for late,key in enumerate(['control','late']):
        saved=OUT/(key+'.npz')
        if saved.exists():continue
        pred=OUT/(key+'.txt')
        t=time.perf_counter()
        orig=block(np.load(DIR/'literal.npz')['x'],ref['positions'],align['sim'],
                   align['x'] if late else None)
        x=np.concatenate([orig,fields(z,late)],1)
        del orig
        if not pred.exists():
            m=lgb.LGBMClassifier(n_estimators=145,num_leaves=31,learning_rate=.07,max_bin=127,
                min_child_samples=100,reg_lambda=6,random_state=304289,n_jobs=6,
                force_col_wise=True,verbosity=-1)
            m.fit(x[:N].reshape(-1,x.shape[2]),target.ravel())
            m.booster_.save_model(str(pred))
            (OUT/(key+'.time')).write_text(str(time.perf_counter()-t))
            del m
        m=lgb.Booster(model_file=str(pred))
        assert m.num_trees()==145
        t=time.perf_counter()
        def score(a):
            return m.predict(a.reshape(-1,a.shape[2]),raw_score=True,num_threads=6).reshape(a.shape[:2])
        s=score(x[N:])
        del x
        extra=score(fields(bridge,late))[:,1:]
        elapsed=float((OUT/(key+'.time')).read_text())
        assert np.isfinite(s).all() and np.isfinite(extra).all()
        np.savez(saved,pool=p[N:],score=s,extra=extra,train=elapsed,seconds=time.perf_counter()-t)
        print(key,'train',round(elapsed,1),'inference',round(time.perf_counter()-t,1),flush=True)

if __name__=='__main__':train()

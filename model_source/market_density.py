"""Cross-bank stability of a fixed listing's empirical exponential normalizer."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp
from sklearn.preprocessing import normalize
from many_bags import partition,buyers,design,sha,threadpool_limits,origin
from identity_control import vectors
from endpoint_trial import F,read,record
from pinned_e5_large import OUT as V1
DOC=V1/'inputs.npz'
REPORT=F/'buyer_partition.json'
SCALE=[32.,16.]
def buyer_space(fit):
    joint=vectors('fit',15199)
    single=buyers()[0]
    joint=normalize(joint-joint[fit].mean(0))
    single=single-single[fit].mean((0,1))
    single/=np.maximum(1.e-7,np.linalg.norm(single,axis=2,keepdims=True))
    return joint,single
def moments(d,q,s):
    events=q.reshape(-1,1024)
    rows=[]
    for i in range(0,len(d),96):
        z=(d[i:i+96]@events.T)*s
        b=logsumexp(z,1)
        rows.append(np.stack([b-np.log(len(events)),np.exp(2*b-logsumexp(2*z,1))]))
    return np.concatenate(rows,axis=1)
def main(check):
    fit,held=partition(1)
    g=design()[0]
    assert not np.intersect1d(g[fit],g[held]).size
    rng=np.random.default_rng(304139)
    a,b,d=np.split(rng.permutation(fit),[3840,7680])
    assert len(d)==1919
    p=vectors('passage',50000)
    p=normalize(p-p.mean(0))[g[d]]
    out=dict(src=[sha(Path(__file__)),sha(DOC),*origin()])
    for channel,x,s in zip(['joint','single'],buyer_space(np.r_[a,b]),SCALE):
        left,eff1=moments(p,x[a],s)
        right,eff2=moments(p,x[b],s)
        cor=float(np.corrcoef(left,right)[0,1])
        eff=np.quantile(np.r_[eff1,eff2],[.1,.5,.9]).round(3).tolist()
        out[channel]=dict(cor=round(cor,6),ess=eff,stable=bool(cor>.6 and eff[1]>20))
        print(channel,out[channel],flush=True)
    if REPORT.exists():assert read(REPORT)==out
    else:
        assert not check
        record(REPORT,out)
if __name__=='__main__':
    with threadpool_limits(3):main('--verify' in sys.argv)

"""Dual-reader dev gate. The two inputs scan opposite sides of a match.
Neither had access to outputs from the other during its training run.
"""
import numpy as np,time,json
from omitted_gate import evaluate,historical,OUT,ROOT,VIEWS,DEV,threadpool_limits
from alignment_kernel import OUT as FIRST
from phrase_layout import OUT as SECOND
CMD='python alignment_kernel.py && python phrase_reader.py && python two_sided.py'
def readings(p,q,k,v,dev):
    cols=[]
    for path in [FIRST,SECOND]:
        z=np.load(path/f'pred_{v}_{dev}.npz')
        assert np.array_equal(p,z['p']) and np.array_equal(q,z['q'])
        cols.append(z['x'])
    return np.stack(cols,axis=2)
def run():
    perf=[json.loads((OUT/(s+'.json')).read_bytes())['rows'][0] for s in ['v408_alignment','v412_context']]
    key='v418_bidirectional'
    z=evaluate(key,readings,CMD,'Joint calibration of independent title and review readers',
           train=sum(p['train_seconds'] for p in perf),peak=max(p['gpu_peak_mib'] for p in perf))
    if z['transfer']:
        historical('v419_joint_market',readings,key,CMD,'Both readers in a joint posterior before competition')
if __name__=='__main__':
    with threadpool_limits(3):run()

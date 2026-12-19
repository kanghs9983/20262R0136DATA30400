"""Compose the locked C10 and C12 slates for longitudinal accounting only."""
import sys
import numpy as np
from ownership_select import D,PUBLIC,BACK,JOIN,OUT,FIXED,save,sha,commit,threadpool_limits,run
from partition_train import MODEL
from ownership_packet import proof

JOINT=D/'joint.npz'
NAMES=['combined','fixed','uncentered','null_adjusted']
REPORT=D/'joint.json'
def audit(check):
    base=np.load(FIXED)
    a=np.load(OUT)
    assert a['inputs']==sha(JOIN) and np.load(JOIN)['proof'].tolist()==proof()
    assert base['sig']==sha(MODEL)
    np.testing.assert_array_equal(base['q'],a['q'])
    info=dict(q=a['q'],inputs=[sha(FIXED),sha(OUT)],tags=NAMES,
              packet=sha(PUBLIC),result=sha(BACK))
    for n in ('race','link'):
        np.testing.assert_array_equal(a[n+'_pred'][0],base[n+'_pred'][-1])
        np.testing.assert_array_equal(a[n+'_cold'],base[n+'_cold'])
        info[n+'_cold']=a[n+'_cold']
        for suffix in ('_count','_pred','_warm'):
            first=base[n+suffix][:1]
            last=a[n+suffix]
            if suffix=='_warm':last=np.repeat(last[None],3,axis=0)
            info[n+suffix]=np.concatenate((first,last))
    if JOINT.exists():
        old=np.load(JOINT)
        for k,v in info.items():np.testing.assert_array_equal(v,old[k])
    else:
        assert not check
        save(JOINT,**info,commit=commit(),fit=a['fit']+base['fit'],
             apply=a['apply']+base['apply']+np.load(D/'partitions.npz')['seconds']+np.load(D/'join.npz')['seconds'])
    run(check,OUT=JOINT,PACK=PUBLIC,GPU=BACK,MAP=JOIN,TAGS=NAMES,
        CMD='python partition_select.py; python ownership_select.py; python ownership_joint.py',
        REPORT=REPORT,prefix='buyer_joint_')
if __name__=='__main__':
    with threadpool_limits(2):audit('--verify' in sys.argv)

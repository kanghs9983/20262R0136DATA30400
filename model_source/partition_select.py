"""Audit all choices after locking the three estimates. Budgets are fixed."""
import time,sys
import numpy as np
from partition_train import (GPU,MODEL,PRIOR,TAGS,D,MAP,TRANSFER,design,commit,
                             save,threadpool_limits,sha)
from foreign_select import select,checkpoint,ROUTES,run

OUT=D/'neural_choices.npz'
CMD='Colab partition_tensor.py on dec18_unordered.npy; download dec18_partitions.npz to outputs/foreign_pair/partitions.npz; python partition_train.py; python partition_select.py'

def assemble(verify):
    start=time.perf_counter()
    _,_,tr,b,_=design()
    q=np.tile(tr,2)
    old=np.load(PRIOR)
    m=np.load(MODEL)
    assert m['proof'].tolist()==[sha(x) for x in (GPU,MAP,PRIOR)]
    temp=np.array([float(np.load(checkpoint(i))['temp'].item()) for i in range(4)])[b[q]]
    info={}
    for n in ROUTES:
        v={k:old[k] for k in (n+'_first',n+'_items')}
        v[n]=np.concatenate([old[n][2:3],m[n]])
        for key,x in zip(('pred','count','warm','cold'),select(n,q,v,temp,fixed=True)):
            info[n+'_'+key]=x
    info.update(q=q,tags=TAGS,result=sha(GPU),packet=sha(TRANSFER),sig=sha(MODEL))
    if OUT.exists():
        z=np.load(OUT)
        for k,a in info.items():np.testing.assert_array_equal(z[k],a)
    else:
        assert not verify
        save(OUT,**info,commit=commit(),fit=m['fit'],apply=float(m['apply'])+time.perf_counter()-start)
if __name__=='__main__':
    with threadpool_limits(2):
        check='--verify' in sys.argv
        assemble(check)
        run(check,OUT=OUT,PACK=TRANSFER,MAP=MAP,GPU=GPU,TAGS=TAGS,CMD=CMD,
            REPORT=D/'neural_result.json',prefix='cut_locator_')

"""Freeze single-query outer predictions before making any comparisons."""
import time
import numpy as np
import torch
from deep_records import ROOT,ROUTES,RACE,LINK,reader,routes,design,sha
from deep_train import ARMS,PRIMARY,model,meta,checked,commit,kind
from graph_tournament import predict,Comparison,preserve,save,threadpool_limits
from setwise_train import pace

TAGS=['sibling_map','full','transfer']+ARMS
def lock(tag):return ROOT/f'{tag}.npz'
def proof():return [sha(v) for v in (RACE,LINK,*[meta(i) for i in range(4)])]
def restore(i,tag):
    state=torch.load(model(i,tag),map_location='cpu',weights_only=True)
    net=Comparison(state['mu'],state['std'])
    net.load_state_dict(state)
    return net.cuda().eval()

def run():
    if all(lock(name).exists() for name in ROUTES):return
    rd=reader()
    g,_,tr,b,_=design()
    for name,q,p,k,s,hist in routes():
        if lock(name).exists():continue
        torch.cuda.reset_peak_memory_stats()
        raw=np.full((len(ARMS),*s.shape),np.nan,'f')
        times=[]
        for i in range(4):
            ix=np.flatnonzero(b[q]==i)
            assert not np.intersect1d(g[checked(i)['train']],g[q[ix]]).size
            nets=[restore(i,tag) for tag in ARMS]
            t=time.perf_counter()
            for start in range(0,len(ix),96):
                rows=ix[start:start+96]
                panel=rd.panel(q[rows],p[rows],k[rows],s[rows])
                for j,tag in enumerate(ARMS):
                    raw[j,rows]=predict(nets[j],panel,kind(tag))
                del panel
            times.append(time.perf_counter()-t)
            print(name,'fold',i,'inference',round(times[-1],1),flush=True)
            pace()
        assert np.isfinite(raw).all()
        orders=np.concatenate([hist,np.stack([preserve(s,k,z) for z in raw]).astype('i2')])
        save(lock(name),q=q,raw=raw,orders=orders,tags=TAGS,inputs=proof(),primary=PRIMARY,
             seconds=times,peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

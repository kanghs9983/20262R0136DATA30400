"""Freeze matched transfer and control decisions on all 300 candidates."""
import sys,time
import numpy as np
import torch
from duel_relay_fit import (D,ARMS,Hybrid,model,receipt,checked,save,
                            sha,EDGES,design,Jury,pace,threadpool_limits,commit)
from donor_tilt import out as incumbent,proof as frozen_proof
from donor_stage import choose
from deep_route import lock as old,proof as prior,ROUTES,routes,predict,restore as reference

TAGS=['combined',*ARMS]
def dest(name):return D/f'fixed_{name}.npz'
def proof(name):return [sha(old(name)),sha(incumbent(name)),sha(EDGES),*[sha(receipt(i)) for i in range(4)]]
def restore(i,tag):
    a=torch.load(model(i,tag),map_location='cpu',weights_only=True)
    net=Jury(a['mu'],a['std'],tag=='duel')
    net.load_state_dict(a)
    return net.cuda().eval()

@torch.inference_mode()
def run(replay=False):
    g,_,tr,b,_=design()
    rd=Hybrid()
    train=[checked(i)['q'] for i in range(4)]
    for name,q,p,k,s,hist in routes():
        frozen=dest(name)
        src=np.load(old(name))
        assert src['inputs'].tolist()==prior() and np.array_equal(src['q'],q)
        assert src['tags'][-1]=='deep'
        if frozen.exists():
            saved=np.load(frozen)
            assert saved['proof'].tolist()==proof(name)
            if not replay:continue
        else:assert not replay
        raw=np.full((len(ARMS),*p.shape),np.nan,'f')
        times=[]
        torch.cuda.reset_peak_memory_stats()
        for i in range(4):
            rows=np.flatnonzero(b[q]==i)
            assert not np.intersect1d(g[q[rows]],g[train[i]]).size
            sample=rows[np.linspace(0,len(rows)-1,24,dtype=int)]
            base=rd.base
            original=reference(i,'deep')
            old_panel=base.panel(q[sample],p[sample],k[sample],s[sample])
            check=predict(original,old_panel,'graph_mlp')
            np.testing.assert_allclose(check,src['raw'][-1,sample],atol=.0001,rtol=.0001)
            if replay:rows=sample
            nets=[restore(i,tag) for tag in ARMS]
            t=time.perf_counter()
            for j in range(0,len(rows),64):
                use=rows[j:j+64]
                panel=rd.panel(q[use],p[use],k[use],s[use])
                for h,net in enumerate(nets):
                    raw[h,use]=predict(net,panel,'graph_mlp')
                del panel
            times.append(time.perf_counter()-t)
            if replay:
                np.testing.assert_allclose(raw[:,rows],saved['values'][1:,rows],atol=.0001,rtol=.0001)
            else:
                print(name,i,'seconds',round(times[-1],1),flush=True)
                pace()
        if replay:continue
        assert np.isfinite(raw).all() and (raw[:,k]==s[k]).all()
        a=np.load(incumbent(name))
        assert a['proof'].tolist()==frozen_proof(name) and np.array_equal(q,a['q'])
        anchor,active=a['pred'][0],a['active']
        values=np.concatenate((src['raw'][-1:],raw))
        top=np.stack([choose(p,k,z,anchor,active) for z in values])
        assert np.array_equal(top[0],anchor)
        assert np.array_equal(top[:,active],np.broadcast_to(anchor[active],top[:,active].shape))
        save(frozen,proof=proof(name),q=q,names=TAGS,values=values,pred=top,active=active,
             seconds=sum(times),peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
    if replay:print('verified all 8 fitted models and both archived training routes')

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--replay' in sys.argv)

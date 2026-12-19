"""Single forward pass for the locked marginal, rotated and observed decisions."""
import time,sys
import numpy as np
import torch
from binding_graph_fit import (D,model,check,audit,design,sha,save,threadpool_limits,
                               commit,Evidence,Binding,pace)
from deep_records import routes
from graph_tournament import take
from duel_relay_route import dest as reference,proof as upstream
from donor_stage import choose

ARMS=['combined','duel','marginal','rotated','observed']
def dest(name):return D/('joint_'+name+'.npz')
def lineage(name):return [sha(reference(name)),*[sha(audit(i)) for i in range(4)]]
def load(i):
    a=torch.load(model(i),map_location='cpu',weights_only=True)
    net=Binding(a['mu'],a['std'])
    net.load_state_dict(a)
    return net.cuda().eval()

@torch.inference_mode()
def run(verify):
    g,_,tr,b,_=design()
    training=[check(i)['q'] for i in range(4)]
    rd=Evidence()
    rot=torch.tensor([2,3,4,0,1],device='cuda')
    for name,q,p,k,s,_ in routes():
        latest=np.load(reference(name))
        assert latest['proof'].tolist()==upstream(name)
        assert np.array_equal(q,latest['q']) and latest['names'].tolist()==['combined','claim','duel']
        file=dest(name)
        if file.exists():
            fixed=np.load(file)
            assert fixed['proof'].tolist()==lineage(name)
            if not verify:continue
        else:assert not verify
        t=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        raw=np.full((3,*s.shape),np.nan,'f')
        for i in range(4):
            net=load(i)
            rows=np.where(b[q]==i)[0]
            assert not np.isin(g[q[rows]],g[training[i]]).any()
            if verify:rows=rows[np.linspace(0,len(rows)-1,24,dtype=int)]
            for l in range(0,len(rows),64):
                use=rows[l:l+64]
                panel=rd.panel(q[use],p[use],k[use],s[use])
                x=take(panel,'graph_mlp')
                z=net.modes(*x)
                assert z.isfinite().all() and (z[:,~x[1]]==x[0][~x[1]]).all()
                if l==0:
                    sample=[a[:4].clone() for a in x]
                    torch.testing.assert_close(net.modes(*sample),z[:,:4],rtol=.0001,atol=.0001)
                    # Jointly permuting reviewer axes and coded occurrences
                    # may change the placebo cycle but never the treatment.
                    sample[2]=sample[2][:,:,rot]
                    code=sample[6][...,1,None]&net.bit
                    sample[6][...,1]=((code[...,rot]>0)*net.bit).sum(-1).byte()
                    sample[7]=sample[7][:,rot]
                    torch.testing.assert_close(net.modes(*sample)[[0,2]],z[[0,2],:4],atol=.0001,rtol=.0001)
                    sample[7].zero_()
                    none=net.modes(*sample)
                    torch.testing.assert_close(none[2],none[0],atol=.000001,rtol=0)
                raw[:,use]=z.cpu().numpy()
            if verify:
                np.testing.assert_allclose(raw[:,rows],fixed['values'][2:,rows],atol=.0001,rtol=.0001)
            print('replay' if verify else 'inference',name,i,len(rows),flush=True)
            if not verify:pace()
        if verify:continue
        assert np.isfinite(raw).all()
        scores=np.concatenate([latest['values'][[0,2]],raw])
        active=latest['active']
        top=np.stack([choose(p,k,row,latest['pred'][0],active) for row in scores])
        assert np.array_equal(top[:2],latest['pred'][[0,2]])
        assert (top[:,active]==top[0,active]).all()
        save(file,proof=lineage(name),q=q,names=ARMS,values=scores,pred=top,active=active,
             seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--verify' in sys.argv)

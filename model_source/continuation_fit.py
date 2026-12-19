"""Use the continuation of the *same* review at both nodes of each
comparison. The matched fit sees identical length, lexical and projected
observations. The other also sees what cannot lie in any of the five heads."""
import sys
import numpy as np
import torch
from graph_inputs import key
from slate_gnn import Comparison
from deep_records import reader
from anchor_fit import run,prior,meta,old,threadpool_limits,sha
from continuation_fields import D,CACHE,sources
from continuation_probe import SUMMARY,read

ARMS={'projected':False,'observed':True}

def log(i,t):return D/f'fit_{i}_{t}.npz'
def cp(i,t):return log(i,t).with_suffix('.pt')
def proof(i):return [sha(CACHE),sha(meta(i)),sha(old(i,'deep')),sha(SUMMARY)]
def check(i,t):
    ref=prior(i)
    a=np.load(log(i,t))
    assert a['proof'].tolist()==proof(i) and a['model']==sha(cp(i,t))
    assert np.array_equal(a['q'],ref['train']) and np.array_equal(a['target'],ref['target'])
    assert np.isfinite(a['loss']).all()
    return a

class Panel:
    def __init__(self):
        self.base=reader()
        a=np.load(CACHE)
        assert a['proof'].tolist()==sources() and float(a['leak'])<.002
        assert read(SUMMARY)['advance'] and read(SUMMARY)['features']==sha(CACHE)
        self.q,self.count=a['q'],a['count']
        assert np.array_equal(self.base.keys,a['keys'])
        d=a['dense']
        for j in range(0,len(d),32768):
            sl=slice(j,j+32768)
            np.testing.assert_allclose(d[sl,0],self.base.x[sl,:,:2],atol=1.e-4)
        self.values=np.concatenate([d[:,1]-d[:,2],d[:,2]],axis=-1)
        self.lex=a['lexical'][:,1::2]

    @torch.no_grad()
    def panel(self,q,p,k,s):
        common,edges,other=self.base.panel(q,p,k,s)
        v,live,x=common
        rows=np.searchsorted(self.q,q)
        assert np.array_equal(self.q[rows],q)
        keys=key(q,p)[~k]
        idx=np.searchsorted(self.base.keys,keys)
        assert np.array_equal(self.base.keys[idx],keys)
        z=np.zeros((*p.shape,5,6),'f')
        z[~k]=np.concatenate([self.values[idx],np.broadcast_to(self.lex[idx,None,:],(len(idx),5,2))],2)
        u=torch.tensor(z,device='cuda')
        weights=v.masked_fill(~live,-1.e5).softmax(1)*live
        rel=u-(u*weights[:,:,None,None]).sum(1,keepdim=True)
        count=torch.as_tensor(self.count[rows],device='cuda').float()
        length=torch.stack([count>0,torch.log1p(count)/5],-1)[:,None].expand(-1,p.shape[1],-1,-1)
        # Keep direct novel matches for both arms. Residual similarities
        # and their conditional margins are the only ablated entries.
        pack=torch.cat([length,u[:,:,:,4:]/3,rel[:,:,:,4:]/2,u[:,:,:,:2]*8,
                        rel[:,:,:,:2]*10,u[:,:,:,2:4]*16,rel[:,:,:,2:4]*18],-1)
        pack=pack.masked_fill(~live[:,:,None,None],0.).half()
        return common,(*edges,pack),other

class Joint(Comparison):
    def __init__(self,mu,std,observed):
        super().__init__(torch.cat([mu,mu.new_zeros(14)]),torch.cat([std,std.new_ones(14)]))
        self.observed=observed
    def forward(self,s,live,x,ix,valid,attr,field,arm):
        f=field.float()
        if not self.observed:
            f=f.clone()
            f[...,10:]=0.
        return super().forward(s,live,torch.cat([x,f],-1),ix,valid,attr,arm)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run('--verify' in sys.argv,arms=ARMS,log=log,cp=cp,check=check,proof=proof,geometry=Panel,kernel=Joint)

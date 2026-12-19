"""Index observed purchase-name links only. A link is an occurrence in a
review of a title or shop word of a live competitor, never a gold insertion."""
import time
import numpy as np
import torch
from bridge_embed import R,REV,save,threadpool_limits
from scope_data import unpack,design,sha,verified,D as W
from scope_trial import matrix
from late_states import parts,batches,TOK
from deep_records import train_rows,provenance
from deep_train import commit
from support_result import ROUTES,slate,read
import origin_decide as base

D=R/'name_context'
D.mkdir(exist_ok=True)
def file(t):return D/f'links_{t}.npz'
def inputs(t):
    return [sha(TOK),sha(W/'title.npz'),sha(W/'store.npz'),REV]+(
        provenance(t) if isinstance(t,int) else [sha(slate(t)),sha(base.dest(t))])
def panel(t):
    if isinstance(t,int):return train_rows(t)
    a=np.load(slate(t))
    assert read(base.REPORT)[t]['sha']==sha(base.dest(t))
    z=np.load(base.dest(t))
    assert np.array_equal(a['q'],z['q']) and z['names'][0]=='combined'
    return a['q'],a['p'],a['k'],z['values'][0],None

def documents():
    docs=(matrix(*unpack('title'))+matrix(*unpack('store'))).astype(bool)
    freq=np.asarray(docs.sum(0)).ravel()
    ok=(freq>0)&(freq<=3500)&(np.arange(len(freq))>103)
    r,c=docs.nonzero()
    packed=np.zeros((50000,(len(freq)+7)//8),'u1')
    np.bitwise_or.at(packed,(r,c//8),(1<<(c%8)).astype('u1'))
    return torch.as_tensor(packed,device='cuda'),ok

def construct(t,tr,words,docs,ok):
    dst=file(t)
    if dst.exists():
        assert np.load(dst)['inputs'].tolist()==inputs(t)
        return
    tic=time.perf_counter()
    q,p,k,_,_=panel(t)
    loc=tr.searchsorted(q)
    assert np.array_equal(tr[loc],q) and p.shape==(len(q),300)
    hits=[]
    for l in range(0,len(q),96):
        sl=slice(l,l+96)
        tok=words[loc[sl]]
        ids=torch.tensor(np.where(ok[tok],tok,0),device='cuda')
        item=torch.tensor(p[sl],device='cuda')
        code=docs[item[:,:,None],(ids//8)[:,None,:]]
        flags=(code>>(ids%8).byte()[:,None,:])&1
        flags.masked_fill_(torch.tensor(k[sl],device='cuda')[:,:,None],0)
        flags.masked_fill_(ids.eq(0)[:,None,:],0)
        i,j,w=flags.nonzero(as_tuple=True)
        hits.append(torch.stack([(i+l)*300+j,w],1).int().cpu().numpy())
    c,v=np.vstack(hits).T
    pos=loc[c//300]*480+v
    assert not k.ravel()[c].any() and ok[words.ravel()[pos]].all()
    assert tuple(c.shape)==tuple(pos.shape)
    save(dst,q=q,candidate=c,occ=pos.astype('i'),inputs=inputs(t),seconds=time.perf_counter()-tic,
         commit=commit(),peak=torch.cuda.max_memory_allocated()/2**20)
    print('panel',t,len(q),'links',len(c),'distinct',len(np.unique(pos)),flush=True)
def run():
    verified()
    g,f,tr,b,h=design()
    assert np.array_equal(tr,np.sort(tr)) and len(tr)==7679
    x=parts(tr)[0].reshape(len(tr),480)
    docs,valid=documents()
    for t in [*ROUTES,*range(4)]:construct(t,tr,x,docs,valid)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(3):run()

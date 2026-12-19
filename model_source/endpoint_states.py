"""Authentic tuned prefix of the training-only reader. No label used for activations."""
import sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from donor_reader import (OUT,PACK,ROOTX,FileLock,threadpool_limits,design,trainable,
    checkpoint,batch,isolate,save,commit,pause,sha,setup,load,CAT)
from reader_transport import identity
DEPTH=18
DIR=OUT/'endpoint'
DIR.mkdir(exist_ok=True)
def dest(i):return DIR/f'states_{i}.npz'
def evidence():return [sha(Path(__file__)),sha(OUT/'open.pt'),sha(PACK),sha(OUT/'open.npz')]
def tune():
    net=setup()
    cp=torch.load(OUT/'open.pt',map_location='cpu',weights_only=True)
    assert cp['done']==320 and cp['tag']=='open'
    load(net,cp['state'])
    for layer in net.encoder.layer[:DEPTH]:layer.requires_grad_(False)
    assert sum(p.numel() for p in trainable(net).values())==3*65536
    return net

def finish(net,x,live):
    bias=(~live[:,None,None,:]).half()*torch.finfo(torch.float16).min
    for layer in net.encoder.layer[DEPTH:]:x=layer(x,attention_mask=bias)[0]
    return F.normalize((x.float()*live.unsqueeze(2)).sum(1))

@torch.no_grad()
def run(i,check):
    assert i in (1,2,3)
    start=time.perf_counter()
    path=dest(i)
    src=evidence()
    g,_,tr,b,h=design()
    q=tr[b[tr]==i]
    if path.exists():
        z=np.load(path)
        assert np.array_equal(z['q'],q) and z['src'].tolist()==src
        if not check:return
    else:assert not check
    ck,key,x,d=identity('open')
    assert not np.isin(g[q],g[d]).any()
    a=np.load(OUT/'open.npz')
    idx=np.argsort(a['q'])
    ix=idx[np.searchsorted(a['q'][idx],q)]
    assert np.array_equal(a['q'][ix],q)
    u=a['u'][ix]
    ids=np.load(PACK)['fit']
    length=(ids[q]>0).sum(1)
    offsets=np.r_[0,np.cumsum(length)]
    pool=np.empty((offsets[-1],1024),'f2') if not check else z['x']
    net=tune()
    order=length.argsort(kind='stable')
    if check:order=order[::19]
    low=1.
    for j in range(0,len(order),6):
        if j%480==0:
            pause()
            print('prefix',i,j,len(order),flush=True)
        r=order[j:j+6]
        token=batch(ids,q[r])
        live,mask=isolate(token,False)
        s=net.embeddings(input_ids=token)
        for layer in net.encoder.layer[:DEPTH]:s=layer(s,attention_mask=mask)[0]
        ix=(offsets[r,None]+np.arange(token.shape[1]))[live.cpu().numpy()]
        stored=s[live].half().cpu().numpy()
        if not check:pool[ix]=stored
        else:assert F.cosine_similarity(torch.tensor(stored).float(),torch.tensor(pool[ix]).float()).min()>.999
        state=torch.zeros_like(s)
        state[live]=torch.as_tensor(pool[ix],device='cuda')
        pred=finish(net,state,live).cpu().numpy()
        low=min(low,float((u[r]*pred).sum(1).min()))
        assert low>.99995,low
    if not check:
        save(path,x=pool,offs=offsets,q=q,src=src,seconds=time.perf_counter()-start,commit=commit())
    print('prefix ready',i,len(order),low)
if __name__=='__main__':
    torch.set_num_threads(2)
    with FileLock(str(ROOTX/'runner.lock'),timeout=1800),threadpool_limits(2):
        run(int(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1].isdigit() else 1,'--verify' in sys.argv)

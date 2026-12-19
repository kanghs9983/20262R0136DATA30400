"""Probe only the 7679 product OOF rows. Targets define diagnostic pairs,
never the token selection, neighbor graph, or the eventual ranking inputs.
"""
import time
import torch
import numpy as np
from torch.nn.functional import normalize
from aspect_fields import DIR,REV,ARMS,threadpool_limits,save,sha,verified,vectors
from relation_probe import design,vote,pairs,individual,N,read,record
from pinned_e5_large import verify
from buyer_slate import DIR as BUY
from scope_residual import collect

@torch.inference_mode()
def encode(net,rows):
    lens=np.count_nonzero(rows,axis=1)
    order=lens.argsort(kind='stable')
    out=np.empty((len(order),1024),'f2')
    for j in range(0,len(order),40):
        i=order[j:j+40]
        ids=torch.as_tensor(rows[i,:lens[i].max()].astype('i'),device='cuda')
        pad=ids.ne(0)
        h=net(input_ids=ids,attention_mask=pad.long()).last_hidden_state
        v=normalize((h.float()*pad.unsqueeze(2)).sum(1)/pad.sum(1,True),dim=1)
        out[i]=v.half().cpu().numpy()
    assert np.abs(np.linalg.norm(out.astype('f'),axis=1)-1).max()<.001
    return out

def examples():
    (q,p,k,_),s,_,_=collect('community','race')
    z=np.load(BUY/'train_expanded.npz')
    assert np.array_equal(z['q'],q) and np.array_equal(z['p'][:,:50],p[:,:50])
    assert np.array_equal(z['incumbent'],s)
    same=np.load(BUY/'train_leaf.npz')['x'][:,:50,3]>0
    g,f,tr,b,h=design()
    assert (f[q]<3).all() and np.array_equal(q,np.tile(tr,2))
    item=p[:,:50]
    win=item==g[q,None]
    y=win.argmax(1)
    i=np.arange(len(q))
    gold=s[i,y]
    r=1+(s>gold[:,None]).sum(1)
    cold=win.any(1)&~k[i,y]&(r>=6)
    a=np.where(~k&~win,np.abs(s-gold[:,None]),np.inf)
    rows=[]
    for subset in [False,True]:
        delta=np.where(same,a,np.inf) if subset else a
        j=delta.argmin(1)
        keep=cold&(delta[i,j]<.2)
        if subset:keep&=same[i,y]
        ids=np.column_stack([y,j])
        rows.append((q[keep],np.take_along_axis(item,ids,1)[keep],r[keep],(gold-s[i,j])[keep]))
    return rows

def cache(sel):
    src=DIR/'inputs.npz'
    rows=np.load(src)
    assert rows['revision']==REV and list(rows['names'])==ARMS
    token=rows['rows']
    net=None
    keys=[]
    for tag,arr in zip(ARMS,token):
        path=DIR/(tag+'_sample.npz')
        if not path.exists():
            if net is None:
                from e5_v1_index import model
                net=model(verify())
            t=time.perf_counter()
            vec=encode(net,arr[sel])
            save(path,x=vec,ix=sel,seconds=time.perf_counter()-t,source=sha(src),revision=REV)
            print(tag,len(sel),round(time.perf_counter()-t,1),flush=True)
        z=np.load(path)
        assert z['source']==sha(src) and z['revision']==REV and np.array_equal(z['ix'],sel)
        keys.append(z['x'].astype('f'))
    return keys

def unit(x):
    return x/np.maximum(.00001,np.linalg.norm(x,axis=-1,keepdims=True))

def run():
    verified()
    target=DIR/'pilot.json'
    if target.exists():return read(target)
    rows=examples()
    sel=np.unique(np.concatenate([u[1] for u in rows]))
    features=cache(sel)
    original=vectors('passage',50000)[sel]
    g,f,tr,b,h=design()
    single=individual()[0]
    center=unit(unit(single-single[f[:N]==0].mean((0,1))).mean(1))
    bundle=vectors('fit',N)
    qb=unit(bundle-bundle[f[:N]==0].mean(0))
    out={}
    for which,(q,p,rank,delta) in zip(('cold','inferred_same'),rows):
        idx=np.searchsorted(sel,p)
        result={'reader':delta}
        for tag,field in zip(['original',*ARMS],[original,*features]):
            # No corpus mean learned on the positive-containing pilot.
            d=field[idx]
            for name,x in [('mean',center),('bundle',qb)]:
                result[tag+'_'+name]=np.einsum('ij,ij->i',x[q],d[:,0]-d[:,1])
        for name,mask in [(which,rank>0),(which+'_21',rank>=21)]:
            if not mask.any():continue
            out[name]={tag:vote(q[mask],v[mask]) for tag,v in result.items()}
            print(name,int(mask.sum()),{k:round(v[0],3) for k,v in out[name].items()},flush=True)
    return record(target,out)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

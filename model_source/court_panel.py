"""Align the exact original competition and its graph with the blind gallery.
Keep the real 300-way order and score for every row including observations
where a memory competitor displaced a nomination; never synthesize a score."""
import sys,time
import numpy as np
import torch
from repeat_panel import HOME,path,panel,sha,save,design,commit,threadpool_limits
from revelation_packet import dst,base,other,inputs,INDEX
from deep_records import reader
from deep_route import restore,lock,proof as parent,checked
from graph_inputs import CAT
from graph_tournament import take
from setwise_train import pace

D=HOME/'court'
D.mkdir(exist_ok=True)
def file(i):return D/f'panel{i}.npz'
def proof(i):
    return [sha(x) for x in (path(i),INDEX,CAT,lock('race'),lock('link'))]+parent()
def menus(i):
    g,_,tr,b,h=design()
    a=np.load(dst(i))
    yield [a[k] for k in ('q','p','k','s')],None
    for n in ('race','link'):
        a=np.load(dst(n))
        rows=b[a['q']]==i
        q,p,k=(a[t][rows] for t in ('q','p','k'))
        if n=='race':s=base(i,q,p)[1]
        else:
            source=np.load(other(i))
            assert source['proof'].tolist()==inputs(i)
            for t,w in zip(('q','p','k'),(q,p,k)):np.testing.assert_array_equal(w,source[t])
            s=source['logits']
        archive=np.load(lock(n))
        assert archive['inputs'].tolist()==parent()
        assert np.array_equal(q,archive['q'][rows])
        yield [q,p,k,s],archive['raw'][-1,rows]

@torch.inference_mode()
def run(rd,i,verify):
    t=time.perf_counter()
    receipt=proof(i)
    if file(i).exists() and not verify:
        assert np.load(file(i))['proof'].tolist()==receipt
        return
    z=panel(i)
    seq=z['seq']
    first=np.load(INDEX)['p'][:,:300]
    original=z['seen']
    g,_,tr,b,h=design()
    kept=checked(i)['train']
    assert not np.intersect1d(g[kept],g[tr[b[tr]==i]]).size
    net=restore(i,'deep')
    offset=0
    blocks=[]
    err=[]
    for (q,p,k,s),reference in menus(i):
        width=len(p)
        m=slice(offset,offset+width)
        assert np.array_equal(q,tr[seq[m]])
        al=first[seq[m]]
        order=al.argsort(1)
        keys=np.sort(al,axis=1)+np.arange(width)[:,None]*50000
        r,c=np.where(~k)
        found=np.searchsorted(keys.ravel(),p[r,c]+r*50000)
        jj=order[r,found%300]
        assert np.array_equal(al[r,jj],p[r,c])
        pos=np.zeros_like(p,dtype='i2')
        pos[r,c]=jj
        assert original[m].sum()==len(r) and original[m][r,jj].all()
        assert not original[m,300:].any()
        if reference is None:
            fit=((p==g[q,None])&~k).any(1)
            assert np.array_equal(kept,q[fit])
        for lo in range(0,width,64):
            sl=slice(lo,lo+64)
            data=take(rd.panel(q[sl],p[sl],k[sl],s[sl]),'graph_mlp')
            vals,ok,x,ix,valid,attr=data
            if reference is not None:
                score=net(*data,'graph_mlp').cpu().numpy()
                err.append(float(abs(score-reference[sl]).max()))
                np.testing.assert_allclose(score,reference[sl],atol=1.e-4,rtol=1.e-4)
            # Exact reviewer evidence lives once per pair. No reviewer or
            # product representation is exported to a remote runtime.
            blocks.append((pos[sl],s[sl].astype('f'),~k[sl],x[:,:,:,:8].cpu().numpy(),
                           ix.short().cpu().numpy(),valid.cpu().numpy(),attr.cpu().numpy()))
        offset+=width
        print('graph replay',i,offset,max(err,default=0),flush=True)
        pace()
    assert offset==len(seq)
    fields=dict(zip(['pos','s','active','edge','ix','valid','attr'],map(np.concatenate,zip(*blocks))))
    if file(i).exists():
        a=np.load(file(i))
        assert a['proof'].tolist()==receipt
        for name,v in fields.items():np.testing.assert_array_equal(v,a[name])
    else:
        assert not verify
        save(file(i),**fields,proof=receipt,seconds=time.perf_counter()-t,error=max(err),commit=commit())
    print('graph checked',i,round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        rd=reader()
        for i in (range(4) if '--all' in sys.argv else [0]):run(rd,i,'--verify' in sys.argv)

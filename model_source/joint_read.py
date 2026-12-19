"""A permutation-equivariant late read of five documents on the verified
local v1 encoder. Each review keeps its own positions, prefix and separator.
Do not use this across reference/query partitions of the memory branch.
"""
import time,sys
import numpy as np
import torch
from torch.nn.functional import normalize
from bridge_embed import D as BASE,R,save,verify,REV,NAME,threadpool_limits,read
from scope_data import design,sha,verified
from deep_train import commit
import e5_v1_index as v1

D=R/'joint_read'
D.mkdir(exist_ok=True)
SPLIT=12
STEP=384
def path(i):return D/f'bundle_{i:04}.npz'
def inputs():
    q=design()[2]
    a=np.load(BASE/'tokens.npz')
    assert a['revision']==REV and len(q)==7679
    x=a['x'].reshape(-1,5,96)[q]
    lengths=np.count_nonzero(x,2)
    assert (lengths>=4).all() and (lengths<=96).all()
    return q,x,np.argsort(lengths.max(1),kind='stable'),[REV,sha(BASE/'tokens.npz'),str(SPLIT)]

@torch.inference_mode()
def contextual(net,x,interact=True):
    b,r,l=x.shape
    ids=torch.as_tensor(x.reshape(b*r,l),device='cuda')
    valid=ids.ne(0)
    h=net.embeddings(input_ids=ids)
    def mask(live):
        return (~live[:,None,None,:]).to(h.dtype)*torch.finfo(h.dtype).min
    m=mask(valid)
    layers=net.encoder.layer
    assert len(layers)==24 and r==5
    for layer in layers[:SPLIT]:h=layer(h,attention_mask=m)[0]
    if interact:
        h=h.reshape(b,r*l,-1)
        m=mask(valid.reshape(b,r*l))
    for layer in layers[SPLIT:]:h=layer(h,attention_mask=m)[0]
    pooled=(h.reshape(b*r,l,-1).float()*valid.unsqueeze(2)).sum(1)
    return normalize(pooled).reshape(b,r,-1)

def test(net,x,q):
    ref=read()[0][q]
    isolated=contextual(net,x,False)
    idx=[2,4,3,0,1]
    j=contextual(net,x)
    shuffled=contextual(net,x[:,idx])
    solo=contextual(net,x[:1])
    errors=[float(torch.linalg.vector_norm(u-v,dim=-1).max()) for u,v in (
        (isolated,torch.as_tensor(ref,device='cuda')),(shuffled,j[:,idx]),(solo,j[:1]))]
    print('isolated, permutation, solo max vector errors',errors,flush=True)
    assert max(errors)<.004
    return errors

def load():
    q,x,order,proof=inputs()
    joint=np.empty((len(q),5,1024),'f')
    secs=peak=0
    for i in range(0,len(q),STEP):
        a=np.load(path(i))
        sl=order[i:i+STEP]
        assert a['proof'].tolist()==proof and np.array_equal(a['q'],q[sl])
        joint[sl]=a['joint']
        secs+=float(a['seconds']);peak=max(peak,float(a['peak']))
        assert a['errors'].max()<.004
    np.testing.assert_allclose(np.linalg.norm(joint,axis=2),1,atol=.001)
    return q,joint,secs,peak

def run():
    q,x,order,proof=inputs()
    verified()
    folder=verify()
    assert NAME=='intfloat/e5-large' and REV=='4dc6d853a804b9c8886ede6dda8a073b7dc08a81'
    net=None
    if '--verify' not in sys.argv:
        for i in range(0,len(q),STEP):
            if path(i).exists():continue
            if net is None:
                net=v1.model(folder)
                torch.cuda.reset_peak_memory_stats()
                errors=test(net,x[:5],q[:5])
            tic=time.perf_counter()
            rows=order[i:i+STEP]
            l=int(np.count_nonzero(x[rows[-1]],1).max())
            bs=min(48,4096//(5*l))
            joint=np.concatenate([contextual(net,x[rows[s:s+bs],:,:l]).half().cpu().numpy()
                                  for s in range(0,len(rows),bs)])
            np.testing.assert_allclose(np.linalg.norm(joint.astype('f'),axis=2),1,atol=.001)
            save(path(i),proof=proof,q=q[rows],joint=joint,errors=errors,seconds=time.perf_counter()-tic,
                 peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())
            if i%(STEP*5)==0:print('queries',i+len(rows),flush=True)
            v1.pace()
    _,_,secs,peak=load()
    print('reconciled',len(q),'seconds, peak MiB',round(secs,2),round(peak))

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

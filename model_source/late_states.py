"""Cache the frozen prefix of the original v1 reader, fit universe only."""
import shutil,time,hashlib
import numpy as np
from bridge_embed import D as ROOT,R,read,save,REV,verify,NAME,threadpool_limits
from scope_data import design,sha,verified
import torch
import torch.nn.functional as F

D=R/'late_tuning'
D.mkdir(exist_ok=True)
TOK=ROOT/'tokens.npz'
DEPTH=22
def parts(tr):
    a=np.load(TOK)
    assert str(a['revision'])==REV
    rows=a['x'].reshape(-1,5,96)[tr].reshape(-1,96)
    ln=np.count_nonzero(rows,1)
    assert (ln>=4).all() and (rows[np.arange(len(rows)),ln-1]==102).all()
    key=hashlib.sha256(tr.tobytes()+rows.tobytes()+REV.encode()+bytes([DEPTH])).hexdigest()
    return rows,ln,np.argsort(ln,kind='stable'),key

def batches(order):
    for i in range(0,len(order),1024):
        yield D/f'l{DEPTH}_{i}.npz',order[i:i+1024]

def attn(live):
    return (~live[:,None,None,:]).half()*torch.finfo(torch.float16).min

def suffix(layers,h,live):
    m=attn(live)
    for layer in layers:h=layer(h,attention_mask=m)[0]
    return F.normalize((h.float()*live.unsqueeze(2)).sum(1))

def decode(x,s):
    return (x.view(-1,16,64).half()*s.unsqueeze(2)).view(-1,1024)

@torch.inference_mode()
def run():
    import e5_v1_index as v1
    torch.set_num_threads(2)
    verified()
    folder=verify()
    assert NAME=='intfloat/e5-large' and REV=='4dc6d853a804b9c8886ede6dda8a073b7dc08a81'
    g,f,tr,b,h=design()
    assert len(tr)==7679 and (f[tr]<3).all()
    rows,ln,order,key=parts(tr)
    want=sum(ln[ix].sum()*1060 for dst,ix in batches(order) if not dst.exists())
    print('tokens / MB needed',ln.sum(),int(want/1e6),flush=True)
    assert shutil.disk_usage(D).free>want+1_500_000_000
    base=read()[0][tr].reshape(-1,1024)
    net=None
    cos=[]
    for dst,ix in batches(order):
        if not dst.exists():
            if net is None:net=v1.model(folder)
            tick=time.perf_counter()
            step=min(144,4096//ln[ix[-1]])
            code,scale,pool=[],[],[]
            for j in range(0,len(ix),step):
                cur=ix[j:j+step]
                ids=torch.tensor(rows[cur,:ln[cur[-1]]],device='cuda')
                live=ids.ne(0)
                m=attn(live)
                x=net.embeddings(input_ids=ids)
                for layer in net.encoder.layer[:DEPTH]:x=layer(x,attention_mask=m)[0]
                y=x[live].reshape(-1,16,64).float()
                s=(y.abs().amax(2).clamp_min(1.e-5)/127).half()
                z=(y/s.unsqueeze(2)).round().clamp(-127,127).to(torch.int8).view(-1,1024)
                x[live]=decode(z,s)
                pool.append(suffix(net.encoder.layer[DEPTH:],x,live).cpu().numpy())
                code.append(z.cpu().numpy())
                scale.append(s.cpu().numpy())
            save(dst,key=key,ix=ix,x=np.vstack(code),scale=np.vstack(scale),pool=np.vstack(pool),
                 seconds=time.perf_counter()-tick,peak=torch.cuda.max_memory_allocated()/2**20)
            v1.pace()
        with np.load(dst) as z:
            assert z['key']==key and np.array_equal(ix,z['ix'])
            v=base[ix]
            cos.append(np.einsum('ij,ij->i',v,z['pool'])/np.linalg.norm(v,axis=1))
            assert cos[-1].min()>.995
        if len(cos)%8==0:print('blocks',len(cos),'cos min',np.min(cos),flush=True)
    print('prefix ready, cos min,median',np.percentile(np.concatenate(cos),[0,50]),flush=True)
if __name__=='__main__':
    with threadpool_limits(2):run()

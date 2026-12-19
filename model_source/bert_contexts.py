"""Frozen BERT activation cache. Only model files from the verified local
directory. Catalog-only compression, streamed in short batches with restart.
"""
import os,time,json
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from transformers import BertConfig,BertModel
from safetensors.torch import load_file
from pinned_bert import OUT,verify
from bert_layout import layout

def encoder():
    folder=verify()
    cfg=BertConfig.from_json_file(str(folder/'config.json'))
    cfg._attn_implementation='sdpa'
    model=BertModel(cfg,add_pooling_layer=False)
    raw=load_file(folder/'model.safetensors',device='cpu')
    state={k[5:].replace('.gamma','.weight').replace('.beta','.bias'):v for k,v in raw.items()
           if k.startswith('bert.') and not k.startswith('bert.pooler.')}
    model.load_state_dict(state,strict=True)
    assert len(state)==197
    return model.requires_grad_(False).eval().to('cuda',dtype=torch.float16)
def gpu(x):return torch.as_tensor(x,device='cuda')
def forward(model,ids,idf):
    t=gpu(ids)
    h=model(input_ids=t,attention_mask=(t>0).long(),output_hidden_states=True).hidden_states
    rep=(h[8]+h[11])*.5
    weights=(idf[t]**.65)
    weights/=weights.sum(1,keepdim=True).clamp(min=1e-4)
    pool=torch.stack([torch.bmm(weights[:,None],h[j].float()).squeeze(1) for j in [4,8,12]],1)
    return rep,pool
def basis(model,ids,idf):
    f=OUT/'basis.npz'
    if not f.exists():
        t=time.perf_counter()
        ids=ids[np.random.default_rng(304444).choice(len(ids),4096,replace=False)]
        x=[]
        for j in range(0,len(ids),96):
            a=ids[j:j+96]
            v,_=forward(model,a,idf)
            x.append(v[gpu(a)>103].float())
        x=torch.cat(x)
        mean=x.mean(0)
        y=x-mean
        s,w=np.linalg.eigh(((y.T@y)/len(x)).cpu().numpy())
        projection=w[:,-128:]/np.maximum(.005,s[-128:])**.25
        np.savez(f,mean=mean.cpu().numpy(),proj=projection,seconds=time.perf_counter()-t)
        print('catalog PCA',len(x),round(time.perf_counter()-t,1),flush=True)
    a=np.load(f)
    return gpu(a['mean']),gpu(a['proj'])

@torch.inference_mode()
def build():
    layout()
    torch.set_num_threads(3)
    torch.cuda.reset_peak_memory_stats()
    z=np.load(OUT/'pieces.npz')
    start=time.perf_counter()
    model=encoder()
    print('raw encoder loaded',sum(p.numel() for p in model.parameters()),flush=True)
    idf=gpu(z['idf'])
    mean,proj=basis(model,z['title'],idf)
    for name,width in [('title',28),('body',36),('review',16)]:
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        ids=z[name]
        lengths=(ids!=0).sum(1)
        order=np.argsort(lengths,kind='stable')
        # Save independent shards. Batches sorted for minimal padding only.
        for a in range(0,len(ids),8192):
            dest=folder/f'{a}.npz'
            if dest.exists():continue
            t=time.perf_counter()
            ix=order[a:a+8192]
            token=[];pooled=[];states=[]
            for b in range(0,len(ix),96):
                ii=ix[b:b+96]
                end=max(width,int((lengths[ii].max()+7)//8)*8)
                batch=ids[ii,:end]
                h,v=forward(model,batch,idf)
                w=gpu(batch)
                rel=idf[w]-.00001*torch.arange(w.size(1),device='cuda')
                loc=rel.argsort(1,descending=True)[:,:width].sort(1).values
                u=h.gather(1,loc[:,:,None].expand(-1,-1,h.size(2))).float()
                short=F.normalize((u-mean)@proj,dim=2)
                states.append(short.half().cpu().numpy())
                pooled.append(v.half().cpu().numpy())
                token.append(w.gather(1,loc).cpu().numpy())
            s=np.concatenate(states);vec=np.concatenate(pooled)
            assert np.isfinite(vec).all() and np.isfinite(s).all()
            temp=folder/'atomic.npz'
            np.savez(temp,ids=np.concatenate(token),index=ix,hidden=s,vec=vec,
                     seconds=time.perf_counter()-t,peak=float(torch.cuda.max_memory_allocated()/2**20))
            os.replace(temp,dest)
            print('BERT',name,a+len(ix),round(time.perf_counter()-start,1),flush=True)
            time.sleep(1.)
def load(name,kind):
    folder=OUT/name
    n=len(np.load(OUT/'pieces.npz')[name])
    seen=np.zeros(n,bool)
    for a in range(0,n,8192):
        z=np.load(folder/f'{a}.npz')
        ix=z['index'];x=z[kind]
        assert not seen[ix].any()
        seen[ix]=True
        if a==0:out=np.empty((n,*x.shape[1:]),dtype=x.dtype)
        out[ix]=x
    assert seen.all()
    return out
def timing():
    seconds=float(np.load(OUT/'basis.npz')['seconds'])
    peak=0.
    for f in OUT.glob('*/*.npz'):
        if not f.stem.isdigit():continue
        z=np.load(f)
        seconds+=float(z['seconds'])
        peak=max(peak,float(z['peak']))
    return seconds,peak
if __name__=='__main__':
    with threadpool_limits(3):build()

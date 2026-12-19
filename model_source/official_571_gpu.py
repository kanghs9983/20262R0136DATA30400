"""Local, restartable official v571 signals. No label access or uploads."""
import os,time,sys,hashlib
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from setwise_train import pace
from fit_large_local import battery_wait
import e5_v1_index as idx
from official_522_inputs import OUT as OLD,save
T=OLD.parent/'v571_official'
T.mkdir(exist_ok=True)
def tokens(raw):
    w=np.load(idx.L.parent/'v444_base/pieces.npz')['idf']
    prefix=np.load(idx.OUT/'inputs.npz')['query'][0,:3]
    individual=np.zeros((len(raw),96),'i')
    individual[:,:3]=prefix
    for i,row in enumerate(raw):
        a=row[row>103][:92]
        individual[i,3:3+len(a)]=a
        individual[i,3+len(a)]=102
    win=[]
    for i in range(0,len(raw),1024):
        t=raw[i:i+1024]
        cs=np.pad(w[t].clip(max=7.).cumsum(1),((0,0),(1,0)))
        start=(cs[:,60:]-cs[:,:-60]).argmax(1)
        win.append(t[np.arange(len(t))[:,None],start[:,None]+np.arange(60)])
    selected=np.vstack(win).reshape(-1,5,60)
    group=np.zeros((len(selected),308),'i')
    group[:,:3]=prefix
    for i,rows in enumerate(selected):
        at=3
        for row in rows:
            text=row[row>103]
            end=min(307,at+len(text))
            if end>at:
                group[i,at:end]=text[:end-at];group[i,end]=102
                at=end+1
            if at>=308:break
        group[i,max(3,at-1)]=102
    return group,individual

def pack():
    f=T/'inputs.npz'
    if not f.exists():
        control=np.load(idx.L.parent/'v444_base/pieces.npz')['review'][idx.N*5:]
        group,single=tokens(control)
        assert np.array_equal(group,np.load(idx.OUT/'inputs.npz')['query'])
        assert np.array_equal(single,np.load(idx.OUT/'individual_inputs.npz')['x'])
        x=np.load(OLD/'pieces.npz')
        group,single=tokens(x['bert'])
        assert group.shape==(19858,308) and single.shape==(99290,96)
        save(f,qids=x['qids'],query=group,individual=single)
        print('all token controls passed',len(group),flush=True)
    return np.load(f)

@torch.inference_mode()
def encode():
    folder=idx.verify()
    src=pack()
    battery_wait()
    model=idx.model(folder)
    for field in ['query','individual']:
        a=src[field];lengths=np.count_nonzero(a,1)
        dst=T/field
        dst.mkdir(exist_ok=True)
        order=np.argsort(lengths,kind='stable')
        for j in range(0,len(a),1024):
            path=dst/f'{j}.npz'
            ix=order[j:j+1024]
            if path.exists():
                z=np.load(path)
                assert str(z['revision'])==idx.REV and np.array_equal(ix,z['ix'])
                continue
            battery_wait();t=time.perf_counter()
            n=max(1,6144//int(lengths[ix[-1]]))
            buf=[]
            for k in range(0,len(ix),n):
                r=ix[k:k+n]
                tok=torch.as_tensor(a[r,:lengths[r[-1]]],device='cuda')
                mask=tok.ne(0)
                h=model(input_ids=tok,attention_mask=mask.long()).last_hidden_state
                avg=(h.float()*mask.unsqueeze(2)).sum(1)/mask.sum(1,keepdim=True)
                buf.append(F.normalize(avg).half().cpu().numpy())
            x=np.vstack(buf)
            np.testing.assert_allclose(np.linalg.norm(x.astype('f'),axis=1),1.,atol=.001)
            seconds=time.perf_counter()-t
            save(path,x=x,ix=ix,seconds=seconds,revision=idx.REV,peak=torch.cuda.max_memory_allocated()/2**20)
            print(field,j+len(ix),len(a),round(seconds,2),flush=True)
            pace()

def read(field,n):
    out=np.empty((n,1024),'f');seen=np.zeros(n,bool)
    for j in range(0,n,1024):
        z=np.load(T/field/f'{j}.npz')
        assert str(z['revision'])==idx.REV
        ix=z['ix']
        assert not seen[ix].any() and len(ix)==len(np.unique(ix))
        out[ix]=z['x'];seen[ix]=True
    assert seen.all()
    return out/np.linalg.norm(out,axis=1,keepdims=True)

@torch.inference_mode()
def passages():
    from conditional_passages import OUT,Reader,data,gpu
    from setwise_train import restore
    from semantic_pairs import SHA
    f=OUT/'done.pt'
    with f.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==SHA
    src=np.load(T/'positions.npz')
    ids=src['qids'];p=src['head']
    inp=np.load(OLD/'pieces.npz')
    assert np.array_equal(ids,inp['qids']) and p.shape==(19858,25)
    battery_wait()
    model=Reader()
    restore(model,torch.load(f,weights_only=True,map_location='cpu'))
    model.eval()
    d=data()
    d['q']=gpu(inp['bert'].reshape(-1,5,96))
    folder=T/'reader';folder.mkdir(exist_ok=True)
    for j in range(0,len(p),128):
        target=folder/f'{j}.npz'
        subset=p[j:j+128]
        if target.exists():
            z=np.load(target)
            assert np.array_equal(z['p'],subset) and str(z['sha'])==SHA
            continue
        battery_wait()
        t=time.perf_counter()
        out=[]
        pairs=np.arange(len(subset)*25)
        with torch.autocast('cuda',dtype=torch.float16):
            for a in range(0,len(pairs),48):
                b=pairs[a:a+48]
                out.append(model(d,gpu(j+b//25),gpu(subset.ravel()[b,None])).cpu().numpy())
        logits=np.concatenate(out).reshape(subset.shape)
        assert np.isfinite(logits).all()
        sec=time.perf_counter()-t
        save(target,p=subset,qids=ids[j:j+128],x=logits,sha=SHA,seconds=sec,peak=torch.cuda.max_memory_allocated()/2**20)
        print('reader',j+len(subset),len(p),round(sec,2),flush=True)
        pace()

if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(3):
        if '--passages' in sys.argv:passages()
        else:encode()

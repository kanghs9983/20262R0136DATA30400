"""Offline, train-only individual witnesses. No old reader or held embeddings."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
from pathlib import Path
import json,time
import numpy as np
from pinned_e5_large import NAME,REV,verify,OUT
from local_postings import OUT as L,N
from threadpoolctl import threadpool_limits
R=L.parent
D=R/'domain_bridge'
D.mkdir(exist_ok=True)
DIR=D/'individual'
DIR.mkdir(exist_ok=True)
def save(path,**kwargs):
    assert not path.exists()
    tmp=path.with_suffix('.part.npz')
    np.savez(tmp,**kwargs)
    tmp.rename(path)
def tokenize(folder):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    prefix=tok.encode('query: ').ids[:-1]
    assert prefix==np.load(OUT/'fit_inputs.npz')['fit'][0,:3].tolist()
    table=np.load(L/'layout.npz')
    train={q['query_id']:q for q in json.loads(Path('data/train_gold.json').read_bytes())}
    bundle=[train[q] for q in table['qids'][:N]]
    idx={x['item_id']:i for i,x in enumerate(json.loads(Path('data/catalog.json').read_bytes()))}
    assert np.array_equal(table['gold'][:N],[idx[q['item_id']] for q in bundle])
    rows=np.zeros((5*N,96),'i')
    rows[:,:3]=prefix
    for start in range(0,N,300):
        raw=[r['text'] for q in bundle[start:start+300] for r in q['reviews']]
        for j,t in enumerate(tok.encode_batch(raw,add_special_tokens=False),start*5):
            a=[x for x in t.ids if x>103][:92]
            rows[j,3:3+len(a)]=a
            rows[j,3+len(a)]=102
    save(D/'tokens.npz',x=rows,revision=REV)
def run():
    from identity_control import verified
    import e5_v1_index as idx
    import torch
    from torch.nn.functional import normalize
    verified()
    folder=verify()
    assert NAME=='intfloat/e5-large' and REV=='4dc6d853a804b9c8886ede6dda8a073b7dc08a81'
    if not (D/'tokens.npz').exists():tokenize(folder)
    z=np.load(D/'tokens.npz')
    assert str(z['revision'])==REV
    rows=z['x']
    assert rows.shape==(5*N,96)
    lengths=np.count_nonzero(rows,1)
    order=np.argsort(lengths,kind='stable')
    net=None
    start=time.perf_counter()
    for j in range(0,len(order),1024):
        file=DIR/f'{j}.npz'
        here=order[j:j+1024]
        if file.exists():
            e=np.load(file)
            assert e['revision']==REV and np.array_equal(here,e['ix'])
            continue
        if net is None:net=idx.model(folder)
        t=time.perf_counter()
        step=4096//int(lengths[here[-1]])
        buf=[]
        with torch.inference_mode():
            for i in range(0,len(here),step):
                sl=here[i:i+step]
                ids=torch.tensor(rows[sl,:lengths[sl[-1]]],device='cuda')
                mask=ids.ne(0)
                h=net(input_ids=ids,attention_mask=mask.long()).last_hidden_state
                v=normalize((h.float()*mask.unsqueeze(2)).sum(1)/mask.sum(1,keepdim=True))
                buf.append(v.half().cpu().numpy())
        x=np.vstack(buf)
        np.testing.assert_allclose(np.linalg.norm(x.astype('f'),axis=1),1,atol=.001)
        save(file,x=x,ix=here,revision=REV,seconds=time.perf_counter()-t,peak=torch.cuda.max_memory_allocated()/2**20)
        if j%8192==0:print('witnesses',j+len(here),round(time.perf_counter()-start,1),flush=True)
        idx.pace()
    print('complete',len(rows),flush=True)
def read():
    x=np.empty((5*N,1024),'f')
    used=np.zeros(len(x),bool)
    secs=peak=0.
    for j in range(0,len(x),1024):
        z=np.load(DIR/f'{j}.npz')
        ix=z['ix']
        assert not used[ix].any() and z['revision']==REV
        x[ix]=z['x']
        used[ix]=True
        secs+=float(z['seconds']);peak=max(peak,float(z['peak']))
    assert used.all()
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=.001)
    return x.reshape(N,5,-1),secs,peak
if __name__=='__main__':
    with threadpool_limits(3):run()

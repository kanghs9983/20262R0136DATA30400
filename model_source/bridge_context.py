"""Short contextual states for joint cross-attention. Fixed v1 backbone, no
fine-tuning or pooling from validation. Basis fitted on catalog entries only."""
import json,time,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from bridge_embed import D,L,N,OUT,REV,save,verify,threadpool_limits
from identity_control import verified

C=D/'context'
C.mkdir(exist_ok=True)
DEPTH=8
DIM=96
STEPS=2048

def development(folder):
    dst=D/'dev_exact.npz'
    if dst.exists():return
    from tokenizers import Tokenizer
    from e5_v1_index import model
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    train={a['query_id']:a for a in json.loads(Path('data/train_gold.json').read_bytes())}
    raw=[r['text'] for q in np.load(L/'layout.npz')['qids'][N:N+800] for r in train[q]['reviews']]
    z=np.load(OUT/'individual_inputs.npz')
    assert z['revision']==REV
    old=z['x'][:4000]
    rows=np.zeros_like(old)
    rows[:,:3]=tok.encode('query: ').ids[:-1]
    for i,t in enumerate(tok.encode_batch(raw,add_special_tokens=False)):
        a=[x for x in t.ids if x>103][:92]
        rows[i,3:3+len(a)]=a
        rows[i,3+len(a)]=102
    ix=np.flatnonzero((old!=rows).any(1))
    assert len(ix)==1
    net=model(folder)
    ids=torch.as_tensor(rows[ix],device='cuda')
    mask=ids.ne(0)
    h=net(input_ids=ids,attention_mask=mask.long()).last_hidden_state
    v=normalize((h.float()*mask.unsqueeze(2)).sum(1)/mask.sum(1,keepdim=True))
    save(dst,tokens=rows,ix=ix,x=v.half().cpu().numpy(),revision=REV)
    print('corrected only',len(ix),flush=True)

def transform(net,a):
    ids=torch.as_tensor(a,device='cuda')
    return net(input_ids=ids,attention_mask=ids.ne(0).long()).last_hidden_state

def basis(net,doc):
    path=C/'basis.npz'
    if not path.exists():
        idx=np.random.default_rng(304).choice(len(doc),320,replace=False)
        buf=[]
        for i in range(0,len(idx),16):
            a=doc[idx[i:i+16]]
            buf.append(transform(net,a)[torch.as_tensor(a>103,device='cuda')].float())
        v=torch.cat(buf)
        u=v.mean(0)
        cov=((v-u).T@(v-u))/len(v)
        _,eig=np.linalg.eigh(cov.cpu().numpy())
        save(path,mu=u.cpu().numpy(),proj=eig[:,-DIM:],revision=REV,depth=DEPTH)
    z=np.load(path)
    assert z['revision']==REV and z['depth']==DEPTH
    return [torch.as_tensor(z[k],device='cuda') for k in ['mu','proj']]

def materialize(net,role,a,n,idf,mu,proj):
    ordered=np.argsort((a!=0).sum(1),kind='stable')
    for j in range(0,len(a),STEPS):
        path=C/f'{role}{j}.npz'
        if path.exists():continue
        t=time.perf_counter()
        ix=ordered[j:j+STEPS]
        sub=a[ix]
        cap=int((sub!=0).sum(1).max())
        # Preserve sequence context before selecting token states. Favor rare, distinct
        # pieces plus distributed coverage, with a title bonus before the separator.
        w=sub.copy()
        w[:,:3]=0
        w[w<=103]=0
        freq=np.argsort(w,axis=1,kind='stable')
        vals=np.take_along_axis(w,freq,axis=1)
        rep=np.take_along_axis(np.c_[np.zeros(len(w),bool),np.diff(vals,axis=1)==0],freq.argsort(1),axis=1)
        score=idf[w]+np.arange(w.shape[1])[None,::-1]*.0001
        if role=='d':score+=2*((sub==102).cumsum(1)==0)
        score-=rep*3
        score+=1.5*(np.arange(w.shape[1])[None,:]%5==3)
        score[w==0]=-100
        take=np.sort(np.argsort(-score,axis=1,kind='stable')[:,:n],1)
        words=np.take_along_axis(w,take,axis=1)
        vec=[]
        batch=3072//cap
        for l in range(0,len(sub),batch):
            y=transform(net,sub[l:l+batch,:cap])
            sel=torch.as_tensor(take[l:l+batch].clip(max=cap-1),device='cuda')
            x=y[torch.arange(len(y),device='cuda')[:,None],sel].float()
            vec.append(normalize((x-mu)@proj,dim=2).half().cpu().numpy())
        v=np.concatenate(vec)
        v[words==0]=0
        assert np.isfinite(v).all()
        save(path,v=v,ids=words.astype('uint16'),ix=ix,seconds=time.perf_counter()-t,
             peak=torch.cuda.max_memory_allocated()/2**20,revision=REV,depth=DEPTH)
        if j%(8*STEPS)==0:print('contexts',role,j+len(ix),flush=True)

@torch.inference_mode()
def run(dev=False):
    verified()
    folder=verify()
    from e5_v1_index import model
    development(folder)
    net=model(folder)
    net.encoder.layer=net.encoder.layer[:DEPTH]
    net.config.num_hidden_layers=DEPTH
    doc=np.load(OUT/'inputs.npz')['passage']
    assert doc.shape==(50000,144)
    mu,proj=basis(net,doc)
    fp=C/'idf.npz'
    if not fp.exists():
        df=np.zeros(net.config.vocab_size,'i')
        for d in doc:df[np.unique(d)]+=1
        w=np.log((len(doc)+1)/(df+1)).astype('f')
        w[:104]=0
        save(fp,w=w)
    idf=np.load(fp)['w']
    if dev:materialize(net,'v',np.load(D/'dev_exact.npz')['tokens'],20,idf,mu,proj)
    else:
        materialize(net,'d',doc,32,idf,mu,proj)
        materialize(net,'q',np.load(D/'tokens.npz')['x'],20,idf,mu,proj)

if __name__=='__main__':
    with threadpool_limits(2):run('--dev' in sys.argv)

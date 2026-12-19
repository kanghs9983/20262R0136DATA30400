"""Local 384-token E5-v1 leaf pilot. Project p.5 permits provided test reviews in training."""
from pathlib import Path
import json,sys,time
from datetime import datetime,timezone,timedelta
import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from seller_reader import path as parent,source,partition,design,vectors,FileLock,ROOTX,sha,save,commit,pause,threadpool_limits
from many_bags import ROOT
from bridge_embed import read,L,REV,verify
from main import words
from endpoint_trial import task,DIR,read as receipt,F as REPORTS
from donor_reader import CAT,verified
from sklearn.preprocessing import normalize

P=ROOT/'leaf384_inputs.npz'
TOK=ROOT/'leaf384_tokens.npz'
OFF=Path('outputs/v571_official')
PRI=DIR/'listing_panel_2.npz'
SEED=304148
def guard():
    if datetime.now(timezone(timedelta(hours=9)))>=datetime(2026,12,19,21,25,0,tzinfo=timezone(timedelta(hours=9))):
        raise InterruptedError('preserve time for verification')
def extended():
    raw=Path('data/catalog.json')
    proof=[sha(Path(__file__)),sha(raw),REV]
    if TOK.exists():
        z=np.load(TOK)
        assert z['proof'].tolist()==proof
        return z['tokens']
    docs=json.loads(raw.read_bytes())
    tok=Tokenizer.from_file(str(verify()/'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    text=np.zeros((50000,384),'i')
    text[:,:3]=tok.encode('passage: ').ids[:-1]
    for j in range(0,len(docs),256):
        lines=[' [SEP] '.join(words(d[k]) for k in ('title','store','features','description')) for d in docs[j:j+256]]
        for i,o in enumerate(tok.encode_batch(lines,add_special_tokens=False),j):
            seq=[v for v in o.ids if v>103 or v==102][:380]
            text[i,3:3+len(seq)]=seq
            text[i,3+len(seq)]=102
    print('384 count beyond 256',int((text[:,256]>0).sum()),flush=True)
    save(TOK,proof=proof,tokens=text)
    return text

def events(field,n):
    x=np.zeros((n,1024),'f')
    seen=np.zeros(n,bool)
    for path in (OFF/field).glob('*.npz'):
        z=np.load(path)
        ix=z['ix']
        assert str(z['revision'])==REV and not seen[ix].any() and len(ix)==len(np.unique(ix))
        x[ix]=z['x']
        seen[ix]=True
    assert seen.all() and np.max(np.abs(np.linalg.norm(x,axis=1)-1))<.001
    return normalize(x)

def proof():
    return [sha(x) for x in [Path(__file__),parent(2),PRI,CAT,TOK,OFF/'inputs.npz',
            Path('data/train_gold.json'),Path('data/test_queries.json'),Path('official_571_gpu.py')]]+[verified()]

@torch.no_grad()
def build():
    torch.set_num_threads(2)
    guard()
    extended()
    if P.exists():
        assert np.load(P)['proof'].tolist()==proof()
        return
    ds=task(2)
    g=design()[0]
    fit,q=partition(2)
    np.testing.assert_array_equal(q,ds['q'])
    assert sha(PRI)==receipt(REPORTS/'listing_panel_2_decision.json')['seal']
    old=np.load(PRI)
    np.testing.assert_array_equal(q,old['q'])
    items=ds['items'][:2]
    cap=ds['cap'][:2]
    ranks=np.argsort(-old['scores'][:2,-1],axis=2,kind='stable')[:,:,:14]
    p=np.take_along_axis(items,ranks,axis=2)
    alive=(cap[:,:,None]>0)&(np.arange(14)<(cap[:,:,None]+4))
    assert not np.isin(p,g[fit]).any()
    print('union',len(np.unique(p[alive])),'budgets',int(alive.sum()),flush=True)
    docs=json.loads(Path('data/catalog.json').read_bytes())
    train={a['query_id']:a for a in json.loads(Path('data/train_gold.json').read_bytes())}
    names=np.load(L/'layout.npz')['qids']
    assert all(docs[g[j]]['item_id']==train[names[j]]['item_id'] for j in fit)
    leaf=np.array([train[names[j]]['category_path'].strip() for j in fit])
    _,cls=np.unique(leaf,return_inverse=True)
    # A strict text firewall against repeated benchmark or training content.
    def digest(x):return ' '.join(x['text'].casefold().split())
    known={digest(r) for a in train.values() for r in a['reviews']}
    pool={a['query_id']:a for a in json.loads(Path('data/test_queries.json').read_bytes())}
    ids=np.load(OFF/'inputs.npz')['qids']
    assert len(pool)==len(np.unique(ids))==len(ids)==19858
    ok=np.array([all(digest(r) not in known for r in pool[j]['reviews']) for j in ids])
    del pool,train,known
    x=read()[0]
    mu=x[fit].mean((0,1))
    y=events('individual',len(ids)*5).reshape(len(ids),5,1024)
    a=normalize(events('query',len(ids))-vectors('fit',15199)[fit].mean(0))
    y-=mu
    y/=np.linalg.norm(y,axis=2,keepdims=True).clip(1.e-7)
    b=normalize(y.mean(1))
    cat=torch.tensor(ds['cat'].T.copy(),device='cuda',dtype=torch.half)
    def infer(w):
        out=[]
        for j,v in enumerate(torch.tensor(w,device='cuda').split(256)):
            if j%32==0:pause()
            s,t=(v.half()@cat).float().topk(2,1)
            out.append(torch.stack([t[:,0],s[:,0]-s[:,1]],1).cpu().numpy())
        return np.concatenate(out).T
    left,margin=infer(a)
    right,gap=infer(b)
    agree=(left==right)&(margin>0)&(gap>0)&ok
    allowed=np.full(50000,-1,int)
    allowed[g[fit]]=np.arange(len(fit))
    accepted=agree&(allowed[left.astype(int)]>=0)
    choices={}
    for i in np.argsort(-np.minimum(margin,gap),kind='stable'):
        if accepted[i]:choices.setdefault(allowed[int(left[i])],i)
    assert choices
    print('consensus',int(agree.sum()),'train-permitted unique',len(choices),flush=True)
    rng=np.random.default_rng(SEED)
    groups=[]
    for c in np.unique(cls):
        ix=rng.permutation(np.where(cls==c)[0])
        for j in range(0,len(ix),6):
            if len(ix[j:j+6])>=4:groups.append(ix[j:j+6])
    # Different products per batch, only leafs from the training split.
    rng.shuffle(groups)
    groups=groups[:192]
    rows=np.concatenate(groups)
    cuts=np.cumsum([0]+list(map(len,groups)))
    assert len(np.unique(rows))==len(rows)
    v=x[fit[rows]]-mu
    v/=np.linalg.norm(v,axis=2,keepdims=True).clip(1.e-7)
    use=np.array([i in choices for i in rows])
    extra=y[[choices.get(i,0) for i in rows]]
    extra[~use]=0
    assert use.sum()>0 and not np.intersect1d(g[fit[rows]],g[q]).size
    print('batches/gold/pseudo',len(groups),len(rows),int(use.sum()),flush=True)
    save(P,proof=proof(),q=q,p=p,alive=alive,cap=cap,slots=ranks,classes=cls[rows],cuts=cuts,
         targets=g[fit[rows]],gold=v,pseudo=extra,used=use,commit=commit())

if __name__=='__main__':
    with FileLock(str(ROOTX/'runner.lock'),timeout=60),threadpool_limits(2):build()

"""C144. Independent local forward pass. No historical decisions or gold links."""
from pathlib import Path
import json,sys,time
import numpy as np
import torch
from sklearn.preprocessing import normalize
from torch.nn import functional as F
from tokenizers import Tokenizer
from dissent_reader import (ROOT,source as training,path,partition,design,vectors,setup,
                            load,embed,sanity,batch,ROOTX,FileLock,threadpool_limits,
                            pause,commit,save,sha,CAT)
from bridge_embed import verify,OUT,REV,L,read
from seller_reader import file as seller,path as weights,TAU
import historic_offer as h

RULE=Path("research_locks/dual_readers.json")
IND=OUT/'individual_inputs.npz'
TAG='open'
def file(tag):
    assert tag==TAG
    return ROOT/'dual_144.npz'

def source(tag):
    assert tag==TAG and sha(h.RULE).startswith('6d1db392e0e7')
    assert sha(RULE).startswith('990654665c59') and TAU==16.
    hashes=json.loads(RULE.read_bytes())['hashes']
    for x in [weights(1),seller(1),path(1,'clean'),path(1,'repeat'),h.RULE,
              Path('seller_reader.py'),Path('dissent_reader.py'),Path('dual_lock.py')]:
        assert sha(x)==hashes[x.name]
    return [sha(x) for x in [Path(__file__),RULE,h.file(tag),IND,Path('bridge_embed.py'),
                             Path('data/train_gold.json')]]+h.source(tag)

def tokens():
    # Same independent 92-token window as the supplied training reviews.
    tok=Tokenizer.from_file(str(verify()/'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    names=np.load(L/'layout.npz')['qids'][-4000:]
    assert len(np.unique(names))==4000
    requested=set(names)
    pool={x['query_id']:x['reviews'] for x in json.loads(Path('data/train_gold.json').read_bytes())
          if x['query_id'] in requested}
    orig=np.load(IND)
    assert orig['revision']==REV
    old=orig['x'][4000:]
    assert old.shape==(20000,96)
    t=np.zeros_like(old)
    t[:,:3]=tok.encode('query: ').ids[:-1]
    for j in range(0,4000,200):
        raw=[r['text'] for q in names[j:j+200] for r in pool[q]]
        assert len(raw)==1000
        for i,r in enumerate(tok.encode_batch(raw,add_special_tokens=False),5*j):
            a=[x for x in r.ids if x>103][:92]
            t[i,3:3+len(a)]=a
            t[i,3+len(a)]=102
    repair=np.flatnonzero((old!=t).any(1))
    print('independent window repairs',len(repair),flush=True)
    return t,repair

def individual(net,fit,requests):
    t,repair=requests
    x=vectors('individual',24000)[4000:]
    probe=np.setdiff1d(np.arange(20000),repair)[:8]
    assert len(probe)==8
    match=embed(net,batch(t,probe),False).cpu().numpy()
    assert (x[probe]*match).sum(1).min()>.9999
    for j in range(0,len(repair),12):
        if j%600==0:pause()
        ix=repair[j:j+12]
        x[ix]=embed(net,batch(t,ix),False).cpu().numpy()
    origin=read()[0][fit].mean((0,1))
    return normalize(x-origin).reshape(4000,5,-1).mean(1)

def contrast():
    cfg=json.loads(RULE.read_bytes())
    assert cfg['branches'][1]=='trained'
    w=np.array(cfg['weights']['race'][1],dtype='d')
    w[:2]-=json.loads(h.RULE.read_bytes())['weights']['race']
    assert w[4]==0
    return w

@torch.inference_mode()
def forward(check,sig,requests):
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    fit,cal=partition(1)
    assert len(fit)==9599 and len(cal)==1920
    z=np.load(h.file(TAG))
    q=np.arange(4000)
    assert z['sig'].tolist()==h.source(TAG) and np.array_equal(z['q'],q)
    catalog=np.load(seller(1))
    assert str(catalog['weight'])==sha(weights(1))
    old=np.load(file(TAG)) if check else None
    t=np.load(h.PACK)['query'][800:]
    assert t.shape==(4000,308)
    frozen=vectors('query',4800)[800:]
    net=setup()
    sanity(net,t,torch.tensor(frozen,device='cuda'),q[:3])
    v=individual(net,fit,requests)
    state=torch.load(path(1,'repeat'),map_location='cpu',weights_only=True)
    assert state['src']==training(1) and state['arm']=='repeat' and state['done']==800
    assert state['parent']==sha(path(1,'clean'))
    load(net,state['state'])
    x=vectors('fit',15199)
    center=torch.tensor(x,device='cuda')[fit].mean(0)
    mu=x[design()[1][:15199]==0].mean(0)
    a=normalize(frozen-mu)
    b=normalize(z['u']-mu)
    order=np.argsort(np.count_nonzero(t,1),kind='stable')
    if check:order=order[::-37].copy()
    result=np.empty((4000,1024),'f')
    for j in range(0,len(order),8):
        if j%400==0:
            pause()
            print('joint',j,len(order),round(time.perf_counter()-start,1),flush=True)
        ix=order[j:j+8]
        u=F.normalize(embed(net,batch(t,ix),False)-center)
        if j==0:
            single=F.normalize(embed(net,batch(t,ix[:1]),False)-center)
            assert (single*u[:1]).sum()>.9999
        result[ix]=u.cpu().numpy()
    w=contrast()
    torch.backends.cuda.matmul.allow_tf32=False
    cat=torch.as_tensor(normalize(np.load(CAT).astype('f').mean(1)),device='cuda')
    listings=torch.as_tensor(catalog['v'],device='cuda')
    assert cat.shape==listings.shape==(50000,1024)
    delta=np.empty((len(order),50000),'f')
    for j in range(0,len(order),96):
        ix=order[j:j+96]
        u=w[0]*a[ix]+w[1]*b[ix]+w[2]*(result[ix]-b[ix])
        x1=torch.as_tensor(u,device='cuda',dtype=torch.float32)
        x2=torch.as_tensor(v[ix],device='cuda')
        delta[j:j+96]=(x1@cat.T+(TAU*float(w[3]))*(x2@listings.T)).cpu().numpy()
        if j==0:
            # Evaluate the full two functions separately, without folding columns.
            c,d,l=[torch.as_tensor(y[ix[:1]],device='cuda')@cat.T for y in (a,b,result)]
            s=TAU*(x2[:1]@listings.T)
            y=json.loads(RULE.read_bytes())['weights']['race'][1]
            k=json.loads(h.RULE.read_bytes())['weights']['race']
            expected=y[0]*c+y[1]*d+y[2]*(l-d)+y[3]*s-(k[0]*c+k[1]*d)
            np.testing.assert_allclose(expected.cpu().numpy(),delta[:1],atol=.0001)
    assert np.isfinite(delta).all()
    if check:
        sim=(result[order]*old['u'][order]).sum(1)
        err=float(np.max(abs(delta-old['delta'][order])))
        print('replay',len(order),float(sim.min()),err,flush=True)
        assert sim.min()>.9999 and err<.05
    else:
        save(file(TAG),q=q,u=result,delta=delta[np.argsort(order)],sig=sig,
             seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()/2**20,
             commit=commit())
        print('archive forward sealed',len(order),flush=True)

def run(check):
    torch.set_num_threads(2)
    sig=source(TAG)
    if file(TAG).exists():
        z=np.load(file(TAG))
        assert z['sig'].tolist()==sig and np.array_equal(z['q'],np.arange(4000))
        if not check:return
    else:assert not check
    requests=tokens()
    with FileLock(str(ROOTX/'runner.lock'),timeout=1950):forward(check,sig,requests)

if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

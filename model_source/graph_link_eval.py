"""Precommitted transfer of both role rules; cannot qualify a submission."""
import time,sys,subprocess
import numpy as np
import torch
from graph_link import ROOT,SOURCE,dst,inputs,design,threadpool_limits,save,sha
from graph_full_run import (GLOCK,weights,graph,Comparison,predict,common_mass,
                            TAGS,preserve,read,FILE as RACE)
from graph_full_eval import VIEWS,ci,rank,metric,ledger,record
from scope_residual import collect

LOCK=ROOT/'locked.npz'
CMD='python graph_full_run.py && python graph_link.py && python graph_link_eval.py'

def proof():
    return [sha(f) for f in [RACE,SOURCE,GLOCK,*[dst(i) for i in range(4)],*[weights(i) for i in range(4)]]]

def slates():
    (q,p,k,_),z=collect('sibling_map','link')[:2]
    a=np.load(SOURCE)
    assert np.array_equal(a['p'],p) and np.array_equal(a['q'],q)
    assert np.array_equal(a['k'][:,:50],k)
    g,f,tr,b,h=design()
    s=np.full(p.shape,np.nan,'f')
    for i in range(4):
        x=np.load(dst(i))
        ix=b[q]==i
        assert x['proof'].tolist()==inputs(i)
        for t in ['q','p','k']:assert np.array_equal(x[t],a[t][ix])
        s[ix]=x['logits']
    assert np.isfinite(s).all() and np.array_equal(q,np.load(RACE)['q'])
    return q,p,a['k'],z,s

def ranked(k,z,s,updated):
    order=lambda x:np.argsort(-x,1,kind='stable')
    old=np.broadcast_to(np.arange(300),k.shape).copy()
    old[:,:50]=order(z)
    keep=preserve(s,k,updated)
    joint=order(common_mass(s,k,updated))
    base=order(s)
    def warm(t):return t[np.take_along_axis(k,t,1)]
    assert np.array_equal(warm(base),warm(joint))
    return np.stack([old,base,keep,joint]).astype('i2')

def run():
    if LOCK.exists():return
    q,p,k,z,s=slates()
    reader=graph()
    g,f,tr,b,h=design()
    raw=np.full_like(s,np.nan)
    t=time.perf_counter()
    for i in range(4):
        state=torch.load(weights(i),weights_only=True,map_location='cpu')
        model=Comparison(state['mu'],state['std'])
        model.load_state_dict(state)
        model.cuda().eval()
        ix=np.flatnonzero(b[q]==i)
        for l in range(0,len(ix),128):
            r=ix[l:l+128]
            panel=reader.panel(q[r],p[r],k[r],s[r])
            raw[r]=predict(model,panel,'graph_mlp')
            del panel
    assert np.isfinite(raw).all()
    orders=ranked(k,z,s,raw)
    save(LOCK,q=q,orders=orders,raw=raw,proof=proof(),tags=TAGS,seconds=time.perf_counter()-t,
         commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         peak=torch.cuda.max_memory_allocated()/2**20)

def evaluate(verify=False):
    z=np.load(LOCK)
    q,p,k,s,t=slates()
    assert z['proof'].tolist()==proof()
    orders=z['orders']
    assert np.array_equal(orders,ranked(k,s,t,z['raw']))
    assert z['tags'].tolist()==TAGS and np.array_equal(z['q'],q)
    assert np.all(np.sort(orders,axis=2)==np.arange(300))
    dest=ROOT/'outcome.json'
    g=design()[0][q]
    pos=p==g[:,None]
    status=np.where(pos.any(1),(pos&k).any(1).astype(int),-1)
    ranks=np.stack([rank(g,np.take_along_axis(p,o,1)) for o in orders])
    top=np.take_along_axis(p[None],orders[:,:,:10],2)
    groups=dict(zip(VIEWS,np.split(np.arange(len(q)),2)))
    hit=(ranks<=10).astype(int)
    summary={'source':sha(LOCK)}
    for v,ix in groups.items():
        rows=metric(ranks,top,0,ix,status)
        for m,r in enumerate(rows):
            r['vs_full']=[int((hit[m,ix]>hit[1,ix]).sum()),int((hit[m,ix]<hit[1,ix]).sum())]
            r['beyond50']=int((hit[m,ix]&~pos[ix,:50].any(1)).sum())
        summary[v]=dict(zip(TAGS,rows))
        print(v,[(r['new'],r['lost'],r['net'],r['by_rank_n_gain_loss']['21'][1],
                   r['beyond50'],r['vs_full']) for r in rows],flush=True)
    summary['ci']={name:{TAGS[j]:ci((hit[i]-hit[j]).reshape(2,-1).mean(0)) for j in [0,1]}
                   for i,name in enumerate(TAGS) if i>1}
    print(summary['ci'])
    if not verify:
        ledger.D=ROOT
        ledger.register('graph_link',CMD,str(z['commit']),TAGS,q,ranks,top,groups,[0]*len(TAGS),
            float(z['seconds'])+sum(float(np.load(dst(i))['seconds']) for i in range(4)),
            max(float(z['peak']),*[float(np.load(dst(i))['peak']) for i in range(4)]))
    if dest.exists():assert summary==read(dest)
    else:
        assert not verify
        record(dest,summary)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        verify='--verify' in sys.argv
        if not verify:run()
        evaluate(verify)

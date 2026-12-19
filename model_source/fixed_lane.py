"""Shared train-only choice test on the two existing, immutable routes.
Features only see request and proposal keys, known roles and baseline logits.
The feature producer is responsible for any additional donor exclusion.
"""
import time,subprocess
import numpy as np
from scipy.special import logsumexp
from witness_slate import ROUTES,preserve,collect,D,design,sha,save,path,estimate
from scope_decision import read,record
from arena_eval import metric,ci,ledger,VIEWS
from strong_match import rank

def instrument(i):
    from witness_mirror import ROOT
    evidence=np.load(ROOT/'choices.npz')
    proofs=evidence['sources'].reshape(4,6)[i].tolist()
    g,f,tr,b,h=design()
    blocks=[]
    for u in range(8):
        if u//2==i:continue
        item=path(i,u)
        assert sha(item)==proofs[len(blocks)]
        a=np.load(item)
        q=a['q']
        assert (h[q]==u).all() and (h[a['train']]==(u^1)).all()
        assert not np.intersect1d(g[q],g[a['train']]).size
        assert a['model']==sha(item.with_suffix('.pt'))
        blocks.append((q,a['p'],a['k'],a['score']))
    q,p,k,s=[np.concatenate(z) for z in zip(*blocks)]
    assert np.array_equal(np.unique(q),tr[b[tr]!=i])
    assert np.all(np.unique(g[q],return_counts=True)[1]==2)
    return q,p,k,s,proofs

def lock(dest,reader):
    if dest.exists():return
    g,f,tr,b,h=design()
    data=[collect('sibling_map',tag)[:2] for tag in ROUTES]
    q=data[0][0][0]
    dims=(2,len(reader.labels),len(q),50)
    order=np.full(dims,-1,'i2')
    logits=np.full(dims,np.nan,'f')
    sources=[];timings=[];fits={}
    for i in range(4):
        row,p,k,s,proofs=instrument(i)
        sources.extend(proofs)
        ix=b[q]==i
        assert not np.intersect1d(g[q[ix]],g[row]).size
        t=time.perf_counter()
        y=p==g[row,None]
        live=(y&~k).any(1)
        assert np.unique(row[live]).size==live.sum()
        features=reader.inputs(i,row,p,k,s)
        assert len(features)+1==len(reader.labels)
        for name,v in zip(reader.labels[1:],features,strict=True):
            assert np.isfinite(v).all()
            tau,w=estimate(s,k,v[:,:,None,:],y,[0])
            fits[f'{name}_{i}']=np.r_[tau,w.ravel()]
        elapsed=time.perf_counter()-t
        t=time.perf_counter()
        for j,((who,items,known,_),base) in enumerate(data):
            assert np.array_equal(who,q)
            mask,val=known[ix],base[ix]
            variants=reader.inputs(i,q[ix],items[ix,:50],mask,val)
            logits[j,0,ix]=val
            order[j,0,ix]=preserve(val,mask,val)
            for l,(name,v) in enumerate(zip(reader.labels[1:],variants,strict=True),1):
                beta=fits[f'{name}_{i}']
                result=val*beta[0]+v@beta[1:]
                assert np.isfinite(result).all()
                logits[j,l,ix]=result
                order[j,l,ix]=preserve(val,mask,logits[j,l,ix])
        timings.append((elapsed,time.perf_counter()-t))
        print('fold',i,'fit',round(elapsed,1),flush=True)
    assert np.all(np.sort(order,axis=3)==np.arange(50))
    save(dest,q=q,orders=order,logits=logits,times=timings,labels=reader.labels,sources=sources,
         hashes=reader.proof(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         readers=[sha(D/f'sibling_map{i}.npz') for i in range(4)],**fits)

def outcome(root,reader,verify=False):
    frozen=root/'choices.npz'
    a=np.load(frozen)
    result=root/'outcome.json'
    assert a['hashes'].tolist()==reader.proof() and list(a['labels'])==reader.labels
    assert a['sources'].tolist()==[sha(path(i,u)) for i in range(4) for u in range(8) if i!=u//2]
    assert a['readers'].tolist()==[sha(D/f'sibling_map{i}.npz') for i in range(4)]
    summary=dict(lock=sha(frozen))
    if result.exists() and not verify:
        prior=read(result)
        assert prior['lock']==summary['lock']
        return prior
    g,f,tr,b,h=design()
    for j,tag in enumerate(ROUTES):
        (q,p,k,_),s,_,_=collect('sibling_map',tag)
        o=a['orders'][j]
        assert np.array_equal(q,a['q']) and np.array_equal(s,a['logits'][j,0])
        assert np.array_equal(q,np.tile(tr,2))
        role=np.take_along_axis(k,o[0],1)
        for ids,v in zip(o,a['logits'][j],strict=True):
            assert np.array_equal(ids,preserve(s,k,v))
            assert np.array_equal(ids[role],o[0][role])
        y=p[:,:50]==g[q,None]
        valid=(y&~k).any(1)
        assert np.unique(q[valid]).size==valid.sum()
        stat=np.where(y.any(1),(y&k).any(1).astype(int),-1)
        ranked=np.take_along_axis(p[None,:,:50],o,axis=2)
        top=ranked[:,:,:10]
        ranks=np.stack([rank(g[q],np.c_[t,p[:,50:]]) for t in ranked])
        assert np.array_equal(ranks[0],np.load(D/f'sibling_{tag}.npz')['r'][-1])
        assert (ranks[:,~valid]==ranks[0,~valid]).all()
        hit=(ranks<=10).astype(int)
        z=a['logits'][j][:,valid].astype(float)
        risk=logsumexp(np.where(k[valid],-np.inf,z),2)-z[:,y[valid]]
        rec=dict(nll=risk.mean(1).tolist())
        panels=dict(zip(VIEWS,np.split(np.arange(len(q)),2)))
        for view,idx in panels.items():
            rows=metric(ranks,top,0,idx,stat)
            for m,r in enumerate(rows):
                r['fold_net']=[int((hit[m,ids]-hit[0,ids]).sum()) for i in range(4) for ids in [idx[b[q[idx]]==i]]]
            rec[view]=dict(zip(reader.labels,rows))
            print(tag,view,[(u['new'],u['lost'],u['net'],u['by_rank_n_gain_loss']['21'][1]) for u in rows])
        choice=reader.labels.index(reader.primary)
        rec['ci']={name:ci((hit[choice]-hit[u]).reshape(2,-1).mean(0)) for u,name in enumerate(reader.labels) if u!=choice}
        print('nll',np.round(rec['nll'],5),'primary',rec['ci'])
        summary[tag]=rec
        if not verify:
            ledger.D=root
            ledger.register(reader.key+'_'+tag,reader.command,str(a['commit']),reader.labels,q,ranks,
                            top,panels,[0]*len(hit),float(a['times'].sum()+reader.seconds()),reader.peak())
    summary['advance']=all(summary['race'][v][reader.primary]['net']>=20 and
        summary['race'][v][reader.primary]['by_rank_n_gain_loss']['21'][1]>=5 and
        summary['link'][v][reader.primary]['net']>0 for v in VIEWS) and all(
        val[0]>0 for val in summary['race']['ci'].values())
    if verify:
        assert read(result)==summary
        return summary
    return record(result,summary)

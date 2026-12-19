"""Screen the evidence left unexplained *after* the actual reader on held products."""
import json,time,subprocess
import numpy as np
import torch
from scope_fit import D,RACE
from scope_fit import LINK,WIDTH,design,source,rank,bins,sha,threadpool_limits
from scope_signal import cache
from scope_data import N,R,save
from arena_eval import ci,ledger,metric

def collect(name,label):
    root={'race':RACE,'link':LINK}[label]
    q,p,prior,k=source(root,'train')
    scores=np.full_like(prior,np.nan)
    full=np.load(root/'slate_train.npz')['p']
    g,f,tr,b,h=design()
    assert np.array_equal(q,np.tile(tr,2))
    elapsed=peak=0.
    for i in range(4):
        z=np.load(D/f'{name}{i}.npz')
        assert z['model']==sha(D/f'{name}{i}.pt')
        assert not np.intersect1d(g[z['q']],g[z['ev']]).size
        assert np.array_equal(np.unique(z['ev']),tr[b[tr]==i])
        for dst,sub in zip(np.split(np.arange(len(q)),2),np.split(np.arange(len(z['ev'])),2)):
            ids=dst[np.searchsorted(q[dst],z['ev'][sub])]
            assert np.array_equal(q[ids],z['ev'][sub]) and np.isnan(scores[ids]).all()
            scores[ids]=z[label][sub]
        elapsed+=float(z['seconds']+z['infer'])
        peak=max(peak,float(z['peak']))
    assert np.isfinite(scores).all()
    return (q,full,k,prior),scores,elapsed,peak

def contest(rootname,names,tag,cmd,extra=None):
    arms=[collect(arm,rootname) for arm in names]
    (q,p,k,prior),_,_,_=arms[0]
    s=[prior]+[z[1] for z in arms]
    if extra is not None:s.extend(extra[1])
    labels=['decoder']+names+([] if extra is None else extra[0])
    g=design()[0][q]
    ev=p[:,:WIDTH]==g[:,None]
    status=np.where(ev.any(1),(ev&k).any(1).astype('i'),-1)
    ranks=[];top=[]
    for a in s:
        o=np.argsort(-a,1,kind='stable')
        arr=np.c_[np.take_along_axis(p[:,:WIDTH],o,1),p[:,WIDTH:]]
        top.append(arr[:,:10]);ranks.append(rank(g,arr))
    ranks=np.stack(ranks);top=np.stack(top)
    result={}
    parts=dict(zip(('main','alternate'),np.split(np.arange(len(q)),2)))
    base=1 if len(names)>1 else 0
    for v,ix in parts.items():
        m=metric(ranks,top,base,ix,status)
        result[v]=dict(zip(labels,m))
        print(rootname,v,*[(a['hits'],a['new'],a['lost']) for a in m])
    d=(ranks<=10).astype(int)
    result['intervals']={arm:{l:ci((d[i]-d[j]).reshape(2,-1).mean(0))
        for j,l in enumerate(labels[:i])} for i,arm in enumerate(labels)}
    path=D/f'{tag}.npz'
    if not path.exists():save(path,q=q,r=ranks,top=top,names=labels)
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    ledger.D=D
    ledger.register(tag,cmd,rev,labels,q,ranks,top,parts,[base]*len(labels),
                    sum(a[2] for a in arms),max(a[3] for a in arms))
    return result

@torch.inference_mode()
def signal():
    (q,full,k,prior),s,_,_=collect('original','race')
    g=design()[0][q];p=full[:,:WIDTH]
    match=p==g[:,None]
    y=match.argmax(1)
    j=np.arange(len(q))
    warm=k[j,y]
    sep=np.where((k==warm[:,None])&~match,np.abs(s-s[j,y,None]),np.inf)
    opp=sep.argmin(1)
    rank1=1+(s>s[j,y,None]).sum(1)
    take=np.where((rank1>5)&match.any(1)&(sep.min(1)<.2))[0]
    put=lambda x:torch.as_tensor(x,device='cuda')
    review=put(cache('q',N*5,20).reshape(N,100))
    title=put(cache('d',50000,32))
    idf=put(np.load(R/'domain_bridge/context/idf.npz')['w'])
    diffs=[]
    for a in range(0,len(take),64):
        ii=take[a:a+64]
        x=review[q[ii]]
        d=title[p[ii]]
        works=((x[:,None,:,None]==d[:,:,None,:])&(x[:,None,:,None]>0)).any(3).float()
        counts=works.sum(1)
        pair=works.transpose(1,2)@works
        idx=torch.arange(100,device='cuda')//20
        separate=(idx[:,None]!=idx[None,:])&(x[:,:,None]!=x[:,None,:])
        # Pair support is sparse for rare marginal evidence. Isolate conjunctions
        # where the two observations separately have ordinary competing explanations.
        single=(counts>=3)&(counts<=32)
        specific=separate&single[:,None,:]&single[:,:,None]
        solo=(pair==1)&specific
        rarity=idf[x]
        credits=(works@solo.float())*works
        shared=(works@specific.float())*works
        count_reviews=(works.view(len(ii),WIDTH,5,-1).sum(3)>0).float().sum(2)
        cond=torch.stack([(works*rarity[:,None,:].square()).sum(2),works.sum(2),count_reviews,
             (works*single[:,None]).sum(2),shared.sum(2),credits.sum(2),
             credits.sum(2)/(shared.sum(2)+1), (works*(counts==1)[:,None]).sum(2)],2).cpu().numpy()
        c=np.arange(len(ii))
        diffs.append(cond[c,y[ii]]-cond[c,opp[ii]])
    delta=np.vstack(diffs)
    labels=['weighted_mass','count','reviews','common','pairs','exclusive_pairs','fraction','monopoly']
    result={}
    for role,active in [('cold',~warm[take]),('warm',warm[take])]:
        tmp={}
        for l,values in zip(labels,delta.T):
            ix=active&(values!=0)
            ok=values[ix]>0
            tmp[l]=[len(ok),float(ok.mean()) if len(ok) else None]
        print(role,[(k,n,round(r,3) if n else None) for k,(n,r) in tmp.items()])
        result[role]=tmp
    return result

if __name__=='__main__':
    with threadpool_limits(2):
        result={'probe':signal()}
        for name in ['race','link']:
            result[name]=contest(name,['original'],'scope_base_'+name,'python scope_fit.py && python scope_residual.py')
        path=D/'base.json'
        if not path.exists():path.write_text(json.dumps(result,indent=2),encoding='utf8')

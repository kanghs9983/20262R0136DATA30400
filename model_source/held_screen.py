"""Probe new information on the full C48 final path with split-mirror training.
Each half's OOF court, training histories and checked reference bank exclude the
opposite half. The final assignment and ordered warm occupants stay unchanged.
"""
from pathlib import Path
import sys,time
import numpy as np
from scipy.special import log_softmax
from held_menus import get,OUT as MENU,D,ROUTES,design,sha,save,commit,threadpool_limits
from quota_intervention import path as frozen
from frontier_audit import F,read,rank,contrast,record
from chance_panel import banks
from study_registry import register
from buyer_population import fit

def calibrate(s,x,y,h,active):
    # A calibration partner can supply held decisions only in the same outer fold.
    orig=log_softmax(s.astype('d'),1)
    diff=x.astype('d')
    diff-=diff.mean(1,keepdims=True)
    v=orig.copy()
    for j in np.unique(h):
        ref=(h==(j^1))&active
        target=h==j
        assert ref.sum()>200 and not (target&ref).any()
        can=diff[ref].std((0,1))>.0001
        xx=diff[ref][:,:,can]
        w=fit(orig[ref],xx,y[ref],np.ones_like(y[ref]))
        v[target]+=diff[target][:,:,can]@w
    assert np.isfinite(v).all()
    return v

def screen(name,tags,prep,signature,cmd,check,run_seconds=0.,gpu=0.):
    start=time.perf_counter()
    a=get()
    z=np.load(frozen('repeat'))
    g,_,tr,b,h=design()
    q=a['q'];n=len(q)
    bank,_=banks()
    np.testing.assert_array_equal(q,z['q'])
    assert np.array_equal(np.unique(h[q]),np.arange(2,8))
    for j in np.unique(h[q]):
        other=q[h[q]==(j^1)]
        assert not np.intersect1d(g[other],g[q[h[q]==j]]).size
        assert not bank[:,4,j,g[other]].any()
    ref=bank[:,4,h[q],g[q]]
    assert (ref.sum(0)==1).all()
    items=a['items']
    src=[sha(MENU),sha(Path(__file__)),*signature]
    cap=a['cap']
    pack=[]
    lls=[]
    live=[]
    base=a['s']
    for k,(p,s) in enumerate(zip(items,base)):
        view=k%2
        assert not bank[view,4,h[q,None],p].any()
        label=p==g[q,None]
        support=label.any(1)
        assert not (support&ref[view]).any()
        wr=z[ROUTES[k//2]][2].reshape(2,n,10)[view]
        # Retain each original slot's cold rank, even when an appended
        # cold position occurs before a retained cold position in the list.
        row,c,seat=np.where(wr[:,:,None]==p[:,None,:10])
        mask=np.zeros_like(wr,dtype=bool)
        mask[row,c]=True
        assert (seat<cap[k,row]).all()
        assert (mask.sum(1)==cap[k]).all()
        chosen=[]
        scores=[]
        for j,feat in enumerate([None,*prep(k)]):
            v=s if feat is None else calibrate(s,feat,label,h[q],support)
            idx=np.argsort(-v,axis=1,kind='stable')[:,:10]
            new=wr.copy()
            new[row,c]=p[row,idx[row,seat]]
            if j==0:assert np.array_equal(new,wr)
            assert (np.diff(np.sort(new,1),axis=1)>0).all()
            chosen.append(new)
            scores.append((label*log_softmax(v.astype('d'),1)).sum(1))
        pack.append(chosen)
        lls.append(scores)
        live.append(support)
    out=D/(name+'_held.npz')
    data=dict(top=np.asarray(pack),signature=src,tags=tags,ll=np.asarray(lls),q=q)
    assert data['top'].shape==(4,len(tags),n,10)
    if out.exists():
        saved=np.load(out)
        for key,v in data.items():np.testing.assert_array_equal(v,saved[key])
    else:
        assert not check
        save(out,**data,seconds=time.perf_counter()-start+run_seconds,commit=commit())
    raw=np.load(out)
    note={'frozen':sha(out)}
    qualifies=[]
    for k,short in enumerate(['race_main','race_alternate','link_main','link_alternate']):
        top=raw['top'][k]
        r=np.stack([rank(g[q],t) for t in top])
        old=(items[k]==g[q,None])
        before=np.where(old.any(1),1+old.argmax(1),51)
        info={}
        for j,t in enumerate(tags):
            d=contrast((r[j],top[j]),(r[0],top[0]))
            event=(r[j]<=10).astype(int)-(r[0]<=10)
            assert not event[ref[k%2]].any() and not event[~live[k]].any()
            d.update(deep=int(((event==1)&(before>20)).sum()),
                     mid=int(((event==1)&(before>10)&(before<=20)).sum()),
                     early=int(((event==-1)&(before<=5)).sum()),
                     folds=[int(event[b[q]==f].sum()) for f in range(1,4)],
                     ll=round(float((raw['ll'][k,j]-raw['ll'][k,0]).sum()),6))
            info[t]=d
        note[short]=info
        print(short,[(d['new'],d['lost'],d['net'],d['deep'],round(d['ll'],2)) for d in list(info.values())[1:]],flush=True)
        register(out=F/(name+'_'+short+'.json'),key=name+'_'+short+'_',scope='train_'+short,
                 tags=tags,q=q,ranks=r,width=10,notes={'result':info,'sha':sha(out)},
                 command=cmd,compute=float(raw['seconds']),peak=gpu,check=check)
    # Pool changes by product only within one route. The two views have
    # opposite reference coverage, hence at most one nonzero response.
    for k,key in enumerate(ROUTES):
        res={}
        for j,t in enumerate(tags):
            former=raw['top'][2*k:2*k+2]
            y=(former==g[q][None,None,:,None]).any(3)
            delta=y[:,j].astype(int)-y[:,0]
            assert (np.abs(delta).sum(0)<=1).all()
            rng=np.random.default_rng(304942)
            d=delta.sum(0)
            sample=np.concatenate([d[rng.integers(n,size=(80,n))].sum(1) for _ in range(50)])
            def total(v):return sum(note[key+'_'+r][t][v] for r in ('main','alternate'))
            res[t]=dict(net=int(d.sum()),ci=np.percentile(sample,[2.5,97.5]).tolist(),
                        deep=total('deep'),ll=total('ll'),early=total('early'))
        note[key]=res
        last=res[tags[-1]]
        qualifies.append(last['net']>=15 and last['deep']>0 and all(
            last[w]>max(res[x][w] for x in tags[:-1]) for w in ['net','ll']))
        print(key,last,flush=True)
    note['advance']=all(qualifies)
    final=F/(name+'_paired.json')
    if final.exists():assert read(final)==note
    else:
        assert not check
        record(final,note)
    print('advance',note['advance'],flush=True)

def locality(check):
    from buyer_locality import OUT,source
    a=np.load(OUT)
    assert a['signature'].tolist()==source()
    x=a['x']
    row=a['row']
    def prep(k):
        # Keep field length and exact total shared, private, pair, buyer support.
        # Only long-form fields have adequate length to study localization.
        xx=x[row[k]]
        flat=lambda a:a.reshape(*xx.shape[:2],-1)
        cnt=flat(xx[:,:,:,:5])
        return [cnt,*[np.concatenate([cnt,flat(xx[:,:,2:,j:j+4])],2) for j in [5,9]]]
    screen('local_claim',['c48','mass','shuffled','true'],prep,[sha(OUT)],
           'python held_menus.py && python buyer_locality.py && python held_screen.py',check,float(a['seconds']))
if __name__=='__main__':
    with threadpool_limits(2):locality('--verify' in sys.argv)

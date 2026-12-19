"""Does letting the five sources attend change identification after the
complete lexical duel, ordinary head, suffix and graph scores? Diagnostics
only on nested training panels. No gold enters the representation cache."""
import time
import numpy as np
import torch
import joint_read as enc
import continuation_fields as old
import continuation_duel as duel
from continuation_probe import score,panels,V,ROUTES,read,record,key,slate
from joint_read import sha,D,design,threadpool_limits,commit,save

CACHE=D/'response.npz'
REPORT=D/'test.json'

def proof():
    return [sha(old.CACHE),sha(old.CAT),*[sha(enc.path(i)) for i in range(0,7679,enc.STEP)]]
def unit(x):
    return x/np.linalg.norm(x,axis=2,keepdims=True).clip(min=1.e-8)

def features():
    if CACHE.exists():
        assert np.load(CACHE)['proof'].tolist()==proof()
        return
    q,h,sec,peak=enc.load()
    tic=time.perf_counter()
    a=np.load(old.CACHE)
    assert a['proof'].tolist()==old.sources() and np.array_equal(a['q'],q)
    keys=a['keys']
    g,f,tr,_,_=design()
    assert np.array_equal(tr,q)
    allx=enc.read()[0]
    donor=np.flatnonzero(f==0)
    assert len(donor)==3840 and donor.max()<len(allx) and not np.intersect1d(g[donor],g[q]).size
    center=allx[donor].mean((0,1))
    ind=unit(allx[q]-center).astype('d')
    linked=unit(h-center).astype('d')
    # Do not count an adaptive reweighting of the same five input
    # vectors as new information. Estimate the component in their span.
    trans=ind.transpose(0,2,1)
    span=((linked@trans)@np.linalg.pinv(ind@trans,rcond=1.e-6,hermitian=True))@ind
    fresh=linked-span
    leak=np.abs(fresh@trans).max()
    assert leak<1.e-3
    x=torch.tensor(np.concatenate([ind,linked-ind,fresh],axis=1),device='cuda',dtype=torch.float)
    cat=torch.tensor(np.load(old.CAT),device='cuda',dtype=torch.float)
    idx=np.searchsorted(keys,q[:,None].astype('int64')*50000+np.array([0,50000]))
    response=np.empty((len(keys),3,5,2),'f')
    for j in range(0,len(q),64):
        l,r=idx[j:j+64].T
        ok=np.arange((r-l).max())[None,:]<(r-l)[:,None]
        p=np.zeros(ok.shape,'i')
        p[ok]=keys[l[0]:r[-1]]%50000
        y=cat[torch.as_tensor(p,device='cuda').long()].flatten(1,2)@x[j:j+64].transpose(1,2)
        response[l[0]:r[-1]]=y.reshape(len(l),-1,2,3,5).permute(0,1,3,4,2).cpu().numpy()[ok]
    np.testing.assert_allclose(response[:,0],a['dense'][:,0],atol=.0001)
    assert np.isfinite(response).all()
    save(CACHE,keys=keys,x=response[:,1:],proof=proof(),commit=commit(),seconds=sec+time.perf_counter()-tic,
         peak=max(peak,torch.cuda.max_memory_allocated()/2**20),leak=float(leak))
    print('cached',len(keys),'pairs, maximum projection overlap',float(leak),flush=True)

def screen():
    a=np.load(CACHE)
    keys=a['keys']
    x=a['x'].mean(2)
    z=np.load(old.CACHE)
    d=z['dense']
    controls=np.concatenate([d[:,0].mean(1),d[:,0].max(1),d[:,1].mean(1),d[:,2].mean(1),z['lexical']],axis=1)
    assert np.array_equal(keys,z['keys'])
    q,_,_,w,g=panels()
    stats={'data':sha(CACHE)}
    for n in ROUTES:
        hist=np.load(duel.dest(n))
        assert read(duel.REPORT)[n]['sha']==sha(duel.dest(n))
        pool=np.load(slate(n))
        assert np.array_equal(q,pool['q']) and np.array_equal(q,hist['q'])
        p,k=pool['p'],pool['k']
        t=(p==g[:,None])&~k
        assert not t[w].any()
        vals=hist['values']
        stats[n]={}
        for v,ix in zip(V,np.split(np.arange(len(q)),2)):
            rows=ix[t[ix].any(1)]
            codes=key(q[rows],p[rows])
            ids=keys.searchsorted(codes).clip(max=len(keys)-1)
            live=~k[rows]
            assert np.array_equal(keys[ids[live]],codes[live])
            control=np.concatenate([controls[ids],vals[:2,rows].transpose(1,2,0)],axis=-1)
            delta=x[ids].mean(-1)
            s=vals[-1,rows]
            r=np.where(live,-s,np.inf).argsort(1,kind='stable').argsort(1)+1
            res={}
            for band,mask in [('all',live),('cut',live&(r>=6)&(r<=50))]:
                for j,name in enumerate(('change','orthogonal')):
                    res[band+'_'+name]=score(control,delta[:,:,j],s,mask,t[rows])
            stats[n][v]=res
            print(n,v,'conditional z, change/orthogonal, all then 6-50',
                  [round(a['z'],2) for a in res.values()],flush=True)
    # One decision for both routes and both conditions, no view-specific rule.
    stats['advance']=all(stats[n][v]['all_change']['z']>1.96 and
                         stats[n][v]['cut_change']['z']>0 for n in ROUTES for v in V)
    if REPORT.exists():assert read(REPORT)==stats
    else:record(REPORT,stats)
    print('advance',stats['advance'])
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        features()
        screen()

"""Can listing differences substitute for absent reference reviews?
Fit a verifier on disjoint siblings, using the deviation of a product from
its catalog neighbourhood in three spaces. Neighbours are chosen before
any queries and do not include an item's target reviews.
"""
import math,time,json
import torch,numpy as np
from scipy.linalg import solve
from sklearn.preprocessing import normalize
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits
import lightgbm as lgb
from large_geometry import read,original
from setwise_train import pace
from fit_large_local import battery_wait
from reference_verifier import source,hard,save
from v522_benchmark import OUT,N,DEV,ROOT,LOCAL,VIEWS,champion,record,ranks,difference
from joint_readout import local,gather,sort,apply_to_slate
from full_shift import shifts
from type_protection import transitions
T=ROOT/'v564_siblings'
T.mkdir(exist_ok=True)
J=ROOT/'v553_joint'
U=ROOT/'v558_identity'
CMD='python cold_neighborhood.py'

@torch.inference_mode()
def neighbourhood(d):
    path=T/'contrast.npz'
    if not path.exists():
        battery_wait();pace()
        t=time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32=False
        bank=torch.as_tensor(d,device='cuda')
        nn=[];dist=[]
        for start in range(0,len(d),400):
            s=bank[start:start+400]@bank.T
            val,ids=s.masked_fill_(s>.98,-torch.inf).topk(16,dim=1)
            nn.append(ids.cpu().numpy().astype('i'))
            dist.append(val.cpu().numpy())
            if start%10000==0:pace()
        save(path,nbr=np.vstack(nn),sim=np.vstack(dist),seconds=time.perf_counter()-t,
             peak=torch.cuda.max_memory_allocated()/2**20)
    z=np.load(path)
    nbr=z['nbr']
    assert np.all(nbr!=np.arange(len(d))[:,None]) and np.isfinite(z['sim']).all()
    local=np.empty_like(d)
    for i in range(0,len(d),256):local[i:i+256]=d[nbr[i:i+256]].mean(1)
    return local,z['sim'],float(z['seconds']),float(z['peak'])

def products(g,d,neigh,sim,rows,q,r):
    # Prediction of listing-specific departures from its closest alternatives.
    a=d[g[rows]]
    gram=a.T@a+np.eye(a.shape[1],dtype='f')*(len(a)/a.shape[1])
    center=r[rows].mean((0,1),dtype='d').astype('f')
    origin=q[rows].mean(0)
    x=normalize(q-origin)
    states=normalize((r-center).reshape(-1,384)).reshape(len(r),5,-1)
    y=normalize(states.mean(1))
    w=solve(gram,a.T@np.column_stack([x[rows],y[rows]]),assume_a='pos')
    prediction=d@w
    population=neigh@w
    channel=[]
    for query,doc,mean in [(x,d,neigh),(x,prediction[:,:1024],population[:,:1024]),
                           (y,prediction[:,1024:],population[:,1024:])]:
        channel.append((query,normalize(doc),normalize(mean),normalize(doc-mean)))
    return channel,states,sim

def features(values,i,p):
    channels,states,sim=values
    def dot(a,b):return np.einsum('ij,ij->i',a,b)
    result=[]
    for start in range(0,len(i),768):
        sl=slice(start,start+768);a=i[sl];b=p[sl]
        base=[];extra=[]
        for q,d,mean,diff in channels:
            base.append(dot(q[a],d[b]))
            near=dot(q[a],mean[b])
            extra.extend([near,base[-1]-near,dot(q[a],diff[b]),dot(d[b],mean[b])])
        for bucket,mat in [(base,d),(extra,diff)]:
            per=np.einsum('ijk,ik->ij',states[a],mat[b])
            bucket.extend([per.min(1),per.max(1),per.mean(1),per.std(1),np.sort(per,1)[:,2]])
        n=len(base)
        extra.extend([sim[b,0],sim[b].mean(1)])
        result.append(np.column_stack(base+extra))
    return np.vstack(result),n

def train(j,g,fold,d,values):
    f=T/f'fit{j}.npz'
    if f.exists():return float(np.load(f)['seconds'])
    t=time.perf_counter()
    use=np.flatnonzero((fold[g[:N]]!=j)&(fold[g[:N]]!=(j+1)%4))
    y=d[g[use]]
    wrong=use[hard(y)]
    assert (wrong!=use[:,None]).all()
    rivals=np.column_stack([use,wrong])
    x,n=features(values,np.repeat(use,9),g[rivals.ravel()])
    labels=(use[:,None]==rivals).ravel()
    assert labels.sum()==len(use)
    for tag,c in [('plain',n),('local',x.shape[1])]:
        model=lgb.train(dict(objective='binary',num_threads=3,num_leaves=15,learning_rate=.07,
               min_data_in_leaf=100,lambda_l2=4.,verbosity=-1,seed=304564,force_col_wise=True),
               lgb.Dataset(x[:,:c],label=labels),num_boost_round=90)
        model.save_model(str(T/f'{tag}{j}.txt'))
    sec=time.perf_counter()-t
    save(f,seconds=sec)
    return sec

def prepare(dev):
    path=T/('dev.npz' if dev else 'held.npz')
    if path.exists():return dict(np.load(path))
    g,_,_,r,d,fold=source()
    near,sim,prep,peak=neighbourhood(d)
    q=np.vstack([read('fit',N)[0],original()[0]])
    assert q.shape==(len(g),1024)
    if dev:
        panel=np.load(ROOT/'v531_innovation/controls.npz')['p']
        h=np.load(OUT/'v458_passage.npz')['base'][:,:25]
        idx=local(panel,h)
        known=np.vstack([np.load(ROOT/f'v310_exchange/dev_{v}.npz')['known'][p] for v,p in zip(VIEWS,np.split(h,2))])
    else:
        z=np.load(J/'held.npz')
        panel=z['p'];idx=z['idx'];h=gather(panel,idx)
        known=np.vstack([np.load(LOCAL/'witness.npz')[v+'_reference'][p] for v,p in zip(VIEWS,np.split(h,2))])
    rows=np.tile(np.arange(len(h)//2)+(N if dev else N+DEV),2)
    assert np.all(rows>=N)
    out=np.zeros((*h.shape,2),'f')
    train_sec=0.;elapsed=0.
    for j in range(4):
        t=time.perf_counter()
        maprows=np.flatnonzero(fold[g[:N]]==(j+1)%4)
        assert not (fold[g[maprows]]==j).any()
        values=products(g,d,near,sim,maprows,q,r)
        elapsed+=time.perf_counter()-t
        train_sec+=train(j,g,fold,d,values)
        t=time.perf_counter()
        a,b=np.where((fold[h]==j)&~known)
        x,n=features(values,rows[a],h[a,b])
        for l,(tag,c) in enumerate([('plain',n),('local',x.shape[1])]):
            model=lgb.Booster(model_file=str(T/f'{tag}{j}.txt'))
            out[a,b,l]=model.predict(x[:,:c],raw_score=True,num_threads=3)
        elapsed+=time.perf_counter()-t
        print('sibling comparison block',j,'pairs',len(a),flush=True)
    assert np.isfinite(out).all()
    save(path,p=h,idx=idx,known=known,logits=out,train=train_sec,seconds=elapsed,prep=prep,peak=peak)
    return dict(np.load(path))

def correction(z,x,k,weight):
    # Change conditional odds of measured unindexed candidates only.
    nz=np.where(k,-np.inf,z)
    raw=z+x*weight
    a=logsumexp(nz,1,keepdims=True)
    b=logsumexp(np.where(k,-np.inf,raw),1,keepdims=True)
    a[~np.isfinite(a)]=0.;b[~np.isfinite(b)]=0.
    return np.where(k,z,raw+a-b)

def development():
    data=prepare(True)
    prior=np.load(ROOT/'v531_innovation/controls.npz')
    fold=prior['fold'];p=prior['p'];idx=data['idx'];k=data['known']
    y=np.tile(np.load(LOCAL/'layout.npz')['gold'][N:N+DEV],2)
    target=data['p']==y[:,None]
    # Apply the learned temperature after the frozen joint and identity models.
    ref=np.load(U/'v559_identity.npz')
    z=np.load(J/'dev.npz')['score']+ref['score']-prior['base']
    old=sort(p,z)
    assert np.array_equal(old,ref['combined'])
    def parts(a):return dict(zip(VIEWS,np.split(a,2)))
    for arm,key in enumerate(['v564_direct','v565_sibling']):
        if (OUT/(key+'.json')).exists():continue
        t=time.perf_counter()
        weights=[]
        x=data['logits'][:,:,arm].astype('d')
        bases=prior['bases']
        for j in range(6):
            train=fold!=j
            assert not np.intersect1d(y[train],y[~train]).size
            a=gather(bases[j] if j<5 else prior['full'],idx).astype('d')
            ok=train&(target&~k).any(1)
            def loss(w):
                s=a[ok]+x[ok]*w
                return .5*(logsumexp(np.where(k[ok],-np.inf,s),1).sum()-s[target[ok]].sum())+4*w*w
            fit=minimize_scalar(loss,method='bounded',bounds=(0,2))
            assert fit.success
            weights.append(float(fit.x))
        train_sec=time.perf_counter()-t
        t=time.perf_counter()
        score=z.copy()
        score[np.arange(len(idx))[:,None],idx]=correction(gather(z,idx),x,k,np.array(weights)[fold,None])
        rank=sort(p,score);elapsed=time.perf_counter()-t
        np.testing.assert_allclose(logsumexp(score,1),logsumexp(z,1),atol=1e-5)
        targetall=p==y[:,None]
        gain=((score-z)*targetall).sum(1)
        info={}
        for i,v in enumerate(VIEWS):
            sl=slice(DEV*i,DEV*(i+1))
            info[v]=dict(change=difference(ranks(rank[sl],y[sl]),ranks(old[sl],y[sl])),
                         gain=float(gain[sl].mean()))
        ok=all(a['gain']>0 and a['change']['net']>0 for a in info.values())
        save(T/(key+'.npz'),score=score,weights=weights)
        record(key,parts(rank),CMD,['Direct cross-space cold verifier','Listing deviations from the nearest 16 products'][arm],
               dict(train=train_sec+float(data['train']),seconds=float(data['seconds'])+elapsed,peak=float(data['peak']),
               scope='cached role representations, joint training of two arms, separate catalog preprocessing',
               prep_seconds=float(data['prep'])),dict(transfer=ok,weights=weights,views=info),
               dev=('v553_plus_v559',parts(old),fold[:DEV]))
        print(info,'weight',round(weights[-1],4),'eligible',ok,flush=True)

def historical():
    key='v566_cold'
    if (OUT/(key+'.json')).exists():return
    choices=[]
    for i,name in enumerate(('v564_direct','v565_sibling')):
        z=json.loads((OUT/(name+'.json')).read_bytes())['details']
        if z['transfer']:choices.append((sum(a['change']['net'] for a in z['views'].values()),i,z['weights'][-1]))
    if not choices:return
    from verify_identity_gain import features as bank
    _,i,w=max(choices)
    data=prepare(False)
    ids,g,a,old=champion()
    t=time.perf_counter()
    z=np.load(J/'held.npz')
    p=z['p'];b=z['score']
    raw=b+bank(False,1,p)@np.load(U/'v559_identity.npz')['beta']
    raw+=logsumexp(b,1,keepdims=True)-logsumexp(raw,1,keepdims=True)
    idx=data['idx']
    raw[np.arange(len(p))[:,None],idx]=correction(gather(raw,idx),data['logits'][:,:,i],data['known'],w)
    pred={};details={}
    for v,part,tilt in zip(VIEWS,np.split(p,2),np.split(raw,2)):
        cand,s,_,(_,_,delta)=shifts(v)
        assert np.array_equal(cand,part)
        pred[v]=apply_to_slate(v,part,tilt,s,ids,a[v],old[v],delta)
        details[v]=transitions(g,np.load(LOCAL/'witness.npz')[v+'_reference'],a[v],pred[v])
    record(key,pred,CMD,'Deploy development-selected cold verifier in the joint readout',
           dict(seconds=time.perf_counter()-t+float(data['seconds']),scope='cached joint readout and cold verification'),details)
if __name__=='__main__':
    with threadpool_limits(3):
        development()
        historical()

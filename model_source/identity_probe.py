"""Natural OOF pilots. Evaluation products are never used for choosing features."""
import json,time,subprocess
import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from identity_control import D,N,SEED,data,estimate,save,sha

def names():
    return ['literal','roles','shuffled_roles','within','shuffled_within']

def evaluate(y,p,z):
    order=np.argsort(-z,axis=1,kind='stable')
    rank=np.take_along_axis(order.argsort(1)+1,(p==y[:,None]).argmax(1)[:,None],1).ravel()
    rank[~(p==y[:,None]).any(1)]=301
    return rank,np.take_along_axis(p,order[:,:10],1)

def ci(delta):
    val,n=np.unique(delta,return_counts=True)
    z=np.random.default_rng(SEED).multinomial(len(delta),n/len(delta),10000)@val
    return np.percentile(z,[2.5,97.5]).tolist()

def directions(z,g,r,c,h):
    t=z[r,c]-z[r,h]
    return np.column_stack([np.sign(t)*.5+.5,-np.logaddexp(0,-t)])

def contrast(a,b):
    r,t=a;s,u=b
    unique=~(t[:,:,None]==u[:,None,:]).any(2)
    delta=(r<=10).astype(int)-(s<=10)
    assert not ((delta!=0)&~unique.any(1)).any()
    return dict(hits=int((r<=10).sum()),n=len(r),new=int((delta==1).sum()),lost=int((delta==-1).sum()),
                net=int(delta.sum()),ci=ci(delta),changes=int(unique.any(1).sum()),edits=int(unique.sum()),
                oracle=int(((r<=10)|(s<=10)).sum()),r10=float((r<=10).mean()),
                mid_new=int(((r<=10)&(s>10)&(s<=50)).sum()))

def close_rival(p,g,score,inv,leaf):
    r,c=np.where(p==g[:,None])
    diff=np.abs(score[r]-score[r,c,None])
    cand=(inv[p[r]]==leaf[r,None])&(p[r]!=g[r,None])
    cand&=diff<=1.
    s=cand.any(1)
    h=np.where(cand,diff,np.inf).argmin(1)
    return r[s],c[s],h[s]

def design(facts,sub):
    return [facts[:,:,:2],facts[:,:,2:9],facts[:,:,9:16],sub[:,:,:1],sub[:,:,1:2]]

def natural(j):
    name=f'test{j}'
    if (D/(name+'.npz')).exists():return
    t=time.perf_counter()
    y,leaf=data()
    f=np.load(D/f'natural{j}.npz')
    ids,part,p,x=f['rows'],f['part'],f['p'],f['x']
    g=y[ids]
    truth=p==g[:,None]
    inv=np.full(50000,-1)
    inv[y[:N]]=leaf
    facts=np.load(D/f'facts{j}.npz')['x']
    blocks=design(facts,f['sub'])
    # Literal agreements AND mismatches belong to the nuisance model.
    common=np.concatenate([x,blocks[0]],axis=2)
    z=np.zeros((len(blocks),*p.shape),'d')
    aug=np.load(D/f'claim{j}.npz')['aug']
    idx=aug[:,0].astype(int)
    coeff=[];sim=[]
    for k in [0,1]:
        tr=part!=k
        te=~tr
        assert not np.intersect1d(g[tr],g[te]).size
        w=estimate(common[tr],np.zeros(p[tr].shape),truth[tr])
        base=common@w
        z[0,te]=base[te]
        # Compare the synthetic edit *increment*, excluding the literal baseline.
        effects=[]
        for i,extra in enumerate(blocks[1:],1):
            beta=estimate(extra[tr],base[tr],truth[tr])
            z[i,te]=base[te]+extra[te]@beta
            if i in [1,2]:
                delta=aug[te[idx],(3 if i==1 else 10):(10 if i==1 else 17)]
                effects.append(delta@beta)
        sim.append(np.column_stack(effects))
    r,c,h=close_rival(p,g,z[0],inv,leaf[ids])
    real=np.stack([directions(a,g,r,c,h) for a in z])
    vals=[evaluate(g,p,a) for a in z]
    ranks,top=map(np.stack,zip(*vals))
    r,c=np.where(truth)
    ll=z[:,r,c]-logsumexp(z[:,r],axis=2)
    log=np.zeros((len(z),len(g)))
    log[:,r]=ll
    save(name,rows=ids,ranks=ranks,top=top,sim=np.vstack(sim),real=real,log=log,
         seconds=time.perf_counter()-t)
    print('completed',j,len(g),'same leaf near ties',real.shape[1],flush=True)

def summarize():
    parts=[np.load(D/f'test{j}.npz') for j in range(4)]
    def join(k,axis=1):return np.concatenate([a[k] for a in parts],axis=axis)
    rows=join('rows',0)
    assert len(rows)==len(np.unique(rows)) and rows.max()<N
    r,t,sim,real,log=join('ranks'),join('top'),join('sim',0),join('real'),join('log')
    report=dict(products=len(rows),natural=int((r[0]<=300).sum()),base_hits=int((r[0]<=10).sum()),
                near_same_leaf=real.shape[1],views=names(),near_choice=real[:,:,0].mean(1).tolist(),
                near_log=real[:,:,1].mean(1).tolist(),
                synthetic=dict(n=len(sim),changed=(sim!=0).sum(0).tolist(),
                               aligned=(sim>0).sum(0).tolist(),inverted=(sim<0).sum(0).tolist()),
                seconds=sum(float(a['seconds']) for a in parts),models={})
    for i in (1,3):
        d={}
        for key,j in [('base',0),('meaning_removed',i+1)]:
            c=contrast((r[i],t[i]),(r[j],t[j]))
            c['mean_log_gain']=float((log[i]-log[j]).sum()/report['natural'])
            c['same_leaf_log_gain']=float((real[i,:,1]-real[j,:,1]).mean())
            c['per_fold_net']=[int((a['ranks'][i]<=10).sum()-(a['ranks'][j]<=10).sum()) for a in parts]
            d[key]=c
        d['advance']=all(a['net']>0 and a['mean_log_gain']>0 for a in d.values())
        report['models'][names()[i]]=d
        print(names()[i],d['advance'],[(x['new'],x['lost'],x['net'],x['ci'],round(x['mean_log_gain'],5),
                round(x['same_leaf_log_gain'],5)) for x in [d['base'],d['meaning_removed']]])
    report['joint_oracle_new']=int(((r[0]>10)&((r[1]<=10)|(r[3]<=10))).sum())
    report['overlap_new']=int(((r[0]>10)&(r[1]<=10)&(r[3]<=10)).sum())
    report['provenance']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    report['frozen']={str(j):sha(D/f'test{j}.npz') for j in range(4)}
    print('baseline',report['base_hits'],len(rows),'role simulation',report['synthetic'],flush=True)
    (D/'probe.json').write_text(json.dumps(report,indent=2),encoding='utf8')

if __name__=='__main__' and not (D/'probe.json').exists():
    with threadpool_limits(3):
        for j in range(4):natural(j)
        summarize()

"""Diagnostic only. Apply each frozen increment once at its own input stage.
A stage substitution is compared to both the matched input and the deployed
training graph. No fitting, selection on outcomes or second dose."""
import time,sys
import numpy as np
from scipy.special import logsumexp
from deep_records import routes
from donor_tilt import D,NAMES,sha,out,proof,save,threadpool_limits,commit,design,read
from whole_audit import rank,ci,record,describe,update_experiments,log_errors,R,TARGET
from identity_probe import contrast
from filelock import FileLock

LABELS=['graph','matched',*NAMES[1:]]
CMD='python donor_stage.py'
def choose(p,k,s,top,active):
    order=np.argsort(-np.where(k,-np.inf,s),axis=1,kind='stable')[:,:10]
    assert not np.take_along_axis(k,order,1).any()
    rows,cols=np.where(~active)
    pos=(~active).cumsum(1)[rows,cols]-1
    result=top.copy()
    result[rows,cols]=p[rows,order[rows,pos]]
    assert (np.diff(np.sort(result,axis=1),axis=1)>0).all()
    return result

def run(verify):
    g,_,tr,b,h=design()
    info=[];logs={}
    extra=np.load(TARGET)['proposed']
    ids=np.load(R/'v257_local_index/layout.npz')['qids']
    result={}
    for name,q,p,k,s,_ in routes():
        t=time.perf_counter()
        a=np.load(out(name))
        assert np.array_equal(q,a['q']) and a['proof'].tolist()==proof(name)
        x=a['values'].astype(float)
        active=a['active']
        anchor=a['pred'][0]
        assert np.array_equal(anchor,choose(p,k,x[0],anchor,active))
        old=x[0]-s
        assert (old[k]==0).all()
        delta=x[1:]-x[0]
        assert not delta[:,k].any()
        vals=np.concatenate((x[0:1],s[None],s[None]+delta))
        top=np.stack([choose(p,k,z,anchor,active) for z in vals])
        assert np.array_equal(top[0],anchor)
        f=D/f'stage_{name}.npz'
        if f.exists():
            z=np.load(f)
            assert z['source']==sha(out(name)) and np.array_equal(z['pred'],top)
        else:
            assert not verify
            save(f,source=sha(out(name)),pred=top,labels=LABELS,commit=commit(),
                 seconds=time.perf_counter()-t)
        z=np.load(f)
        truth=p==g[q,None]
        cold=(truth&~k).any(1)
        y=truth.argmax(1)
        eligible=truth.any(1)|(extra==g[q,None]).any(1)
        ranks=np.stack([rank(g[q],t) for t in top])
        hits=(ranks<=10).astype(int)
        assert (hits[:,~cold]==hits[0,~cold]).all()
        w=np.where(k,-np.inf,s.astype(float))
        w=np.exp(w-logsumexp(w,1,keepdims=True))
        def residual(a):return (a-(a*w).sum(1,keepdims=True))*np.sqrt(w)
        a1=residual(old)
        a2=residual(delta[-1])
        data={'sha':sha(f),'cosine':float((a1*a2).sum()/np.sqrt((a1*a1).sum()*(a2*a2).sum()))}
        for v,ix in zip(['main','alternate'],np.split(np.arange(len(q)),2)):
            u=ix[cold[ix]]
            tab={}
            for j,label in enumerate(LABELS):
                z0=contrast((ranks[j,ix],top[j,ix]),(ranks[1,ix],top[1,ix]))
                z0['vs_graph']=contrast((ranks[j,ix],top[j,ix]),(ranks[0,ix],top[0,ix]))
                z0['nll']=float((logsumexp(np.where(k[u],-np.inf,vals[j,u]),1)-vals[j,u,y[u]]).mean())
                tab[label]=z0
                exp='donor_stage_'+name+'_'+label
                row=describe(exp,ranks[j,ix],10,ranks[1,ix],v,'training OOF stage audit only',
                             CMD,float(z['seconds']),candidate_hit=eligible[ix])
                row.update(git_commit=str(z['commit']),validation_queries=len(ix),changed_queries=z0['changes'],
                           baseline_version='donor_stage_'+name+'_matched')
                info.append(row)
                logs.setdefault(exp,[]).append((v,ids[q[ix]],ranks[1,ix],ranks[j,ix]))
            data[v]=tab
            print(name,v,[(t['net'],t['vs_graph']['net'],round(t['nll'],5)) for t in tab.values()],flush=True)
        data['vs']={t:ci((hits[-1]-v).reshape(2,-1).mean(0)) for t,v in zip(LABELS,hits)}
        print(name,'cos',round(data['cosine'],4),data['vs'],flush=True)
        result[name]=data
    file=D/'stage.json'
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if file.exists():assert read(file)==result
        else:
            assert not verify
            update_experiments(info)
            for key,rows in logs.items():log_errors(key,rows)
            record(file,result)

if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

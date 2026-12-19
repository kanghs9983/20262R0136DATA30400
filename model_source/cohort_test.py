"""Direct mechanism test, independent of the historical downstream stack.
Reassemble markets, never modify a row's evidence, candidates or length.
"""
import json,subprocess,time
import numpy as np
from threadpoolctl import threadpool_limits
from cohort_search import OUT,LOCAL,DEV,N,WIDTH
from cavity_exchange import cavity
from audit_rank_disagreement import paired
from audit_local_index import log_errors
from retrieval_audit import describe,update_experiments

def markets(k,mode):
    z=np.load(OUT/f'market{k}.npz')
    head=np.load(OUT/f'choice{k}.npz')
    row=z['take'][DEV:]
    u=z['vec'][DEV:]
    if mode=='full':
        yield row,z['p0'][DEV:],head['s0'][DEV:],u[:,0],np.zeros(len(row),int)
        return
    rng=np.random.default_rng(319+k)
    order=rng.permutation(np.flatnonzero(~np.load(OUT/'dups.npy')[row]))
    n=len(order)//2
    a,b=order[:n],order[n:2*n]
    # The short rows stay put. Swap some long rows across two equally sized
    # markets, producing identical marginals for every individual query.
    m=int(n*mode)
    p=[z[f'p{j}'][DEV:] for j in (1,2)]
    s=[head[f's{j}'][DEV:] for j in (1,2)]
    for lo,hi in [(a,b),(b,a)]:
        tail=np.r_[lo[:m],hi[m:]]
        idx=np.r_[lo,tail]
        assert len(np.unique(idx))==2*n-m
        def stack(x):return np.vstack([x[0][lo],x[1][tail]])
        yield row[idx],stack(p),stack(s),np.vstack([u[lo,1],u[tail,2]]),np.repeat([1,2],n)

def ranks(p,s,g):
    y=p==g[:,None]
    right=s[np.arange(len(y)),y.argmax(1)]
    c=(s>right[:,None])|((s==right[:,None])&(np.arange(p.shape[1])<y.argmax(1)[:,None]))
    return np.where(y.any(1),c.sum(1)+1,np.iinfo('i').max)

def rotate(pressure,s):
    byrank=np.argsort(-s,1,kind='stable').reshape(len(s),-1,10)
    x=np.arange(len(s))[:,None,None]
    out=pressure.copy()
    out[x,byrank]=pressure[x,np.roll(byrank,5,2)]
    return out

def independent(p,s,v,k):
    return cavity(p,s,[1.,0.])[0]

def run(key,mode,method,price=independent,command='python cohort_test.py',negative=False):
    dst=OUT/(key+'.json')
    if dst.exists():return
    data=np.load(LOCAL/'layout.npz')
    g=data['gold']; qid=data['qids']
    results=[];train=score=peak=0.;extra=[]
    for k in range(4):
        z=np.load(OUT/f'choice{k}.npz')
        raw=np.load(OUT/f'market{k}.npz')
        train+=float(z['train'])
        score+=float(z['scoring']+raw['seconds'])
        peak=max(peak,float(raw['gpu_mb']))
        for i,p,s,v,typ in markets(k,mode):
            t=time.perf_counter()
            a=price(p,s,v,k)
            if isinstance(a,tuple):
                a,meta=a
                extra.append(meta)
            if negative:a=rotate(a,s)
            assert np.isfinite(a).all()
            r=ranks(p,s-a,g[i])
            score+=time.perf_counter()-t
            base=ranks(p,s,g[i])
            assert np.array_equal(base<=WIDTH,r<=WIDTH)
            results.append(np.column_stack([i,typ,base,r,np.full(len(i),k)]))
    table=np.vstack(results)
    table=table[np.lexsort((table[:,0],table[:,1]))]
    i,typ,b,r,fold=table.T
    assert len(np.unique(i*3+typ))==len(i)
    if mode=='full':assert np.array_equal(i,np.arange(N))
    else:
        assert np.array_equal(i[typ==1],i[typ==2])
        if key!='v320_single':
            prev=np.load(OUT/'v320_single.npy')
            assert np.array_equal(table[:,:3],prev[:,:3])
    d=(r<=10).astype(int)-(b<=10)
    row=describe(key,r,WIDTH,b,'omitted_'+str(mode),method,command,score)
    row.update(baseline_version='cohort_head',baseline_r10=float((b<=10).mean()),
               validation_queries=len(r),git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
               train_seconds=train,gpu_peak_mib=peak)
    grouped=d if mode=='full' else d.reshape(2,-1).sum(0)
    report=dict(row=row,fold_net=np.bincount(fold,weights=d).astype(int).tolist(),
                descriptive_ci=paired(grouped),extra=extra,products=len(grouped))
    np.save(OUT/(key+'.npy'),table)
    update_experiments([row])
    log_errors(key,[(row['partition']+'_slots'+str(j),qid[i[typ==j]],b[typ==j],r[typ==j]) for j in np.unique(typ)])
    note=(f"{key} task-only mechanism, {len(r)} queries, {len(grouped)} products, "
          f"{row['baseline_r10']:.5f} to {row['r10']:.5f}, +{row['new_hits']}/-{row['lost_hits']}, "
          f"net {d.sum():+d}, folds {report['fold_net']}, CI {report['descriptive_ci']}. {method}")
    with open('EXPERIMENT_STATE.md','a',encoding='utf8') as out:out.write('\n'+note+'\n')
    dst.write_text(json.dumps(report,indent=2))
    print(note,flush=True)

if __name__=='__main__':
    with threadpool_limits(3):
        run('v319_unique','full','Five reviews with independent competing offers')
        run('v319_rotated','full','Control with prices rotated within ranks',negative=True)
        for arm,rate in [('single',0),('mixed',.2),('double',1)]:
            run('v320_'+arm,rate,'Disjoint 2 and 3 review queries, matched markets, single-owner BP')

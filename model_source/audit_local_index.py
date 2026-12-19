"""Lock each retrieval result before reading development, historical labels or champion predictions."""
import sys,json,time,subprocess,csv
from pathlib import Path
import numpy as np
from local_postings import OUT,N,DEV
from retrieval_audit import describe,ranks_of,update_experiments,ERRORS

BASE='v241_uncertainty'
names={'mined':'v257_fields','gold':'v257_impact','distilled':'v258_distilled',
       'gold_scope':'v260_gold_scope','distilled_scope':'v260_distilled_scope',
       'reranked':'v259_tree','direct_tree':'v259_fields_tree'}
def difference(r,c):
    a=(r<=10).astype(int)-(c<=10)
    n=len(a)
    # Paired bootstrap resampled at product level, using the exact empirical 3-point law.
    counts=np.random.default_rng(304257).multinomial(n,np.bincount(a+1,minlength=3)/n,size=20000)
    ci=np.percentile(counts[:,2]-counts[:,0],[2.5,97.5])
    return dict(net=int(a.sum()),new=int((a>0).sum()),lost=int((a<0).sum()),ci95=ci.tolist())

def log_errors(key,groups):
    # Preserve all historical rows and their legacy header. Reference here is v241.
    with ERRORS.open('a',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        for v,ids,old,r in groups:
            writer.writerows([key,v,q,int(a<=10),int(b<=10),int(a>10>=b),int(a<=10<b),
                              '','','','',int(b) if b<=300 else ''] for q,a,b in zip(ids,old,r,strict=True))

def read(method):
    z=np.load(OUT/(method+'.npz'))
    rank=z['rank'][-4800:]
    assert rank.shape==(4800,300) and rank.min()>=0 and rank.max()<50000
    assert (np.diff(np.sort(rank,axis=1),axis=1)>0).all()
    return z,rank

def audit(method):
    key=names[method]
    report=OUT/(key+'.json')
    if report.exists():
        print(key,'already logged')
        return
    z,rank=read(method)
    layout=np.load(OUT/'layout.npz')
    g=layout['gold'][N:]
    assert not np.intersect1d(layout['gold'][:N],g).size
    qids=layout['qids'][-4000:]
    p=np.load('outputs/v241_cold_uncertainty/predictions.npz')
    assert np.array_equal(p['qids'],qids)
    r=ranks_of(rank,g)
    a=read({'distilled':'gold','reranked':'distilled','direct_tree':'mined',
            'distilled_scope':'gold_scope'}.get(method,'mined'))[1]
    ref=ranks_of(a,g)
    data=dict(dev_hits=int((r[:DEV]<=10).sum()),dev_delta=difference(r[:DEV],ref[:DEV]),
              comparison=difference(r[DEV:],ref[DEV:]),index_seconds=float(layout['seconds']))
    if method in ('reranked','distilled','direct_tree'):
        data['shared_teacher_seconds']=float(np.load(OUT/'teacher.npz')['seconds'])
    old=[]
    rows=[]
    err=[]
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    cmd='python local_postings.py'
    if method!='mined':cmd+=' && python local_matches.py'
    if method in ('reranked','distilled','direct_tree'):cmd+=' && python local_teacher.py'
    if method in ('gold','distilled','reranked'):cmd+=' && python local_student.py '+('gold' if method=='gold' else 'distilled')
    if method in ('reranked','direct_tree'):cmd+=' && python local_rerank.py'
    if method.endswith('_scope'):
        cmd+=' && python local_teacher.py && python local_student.py gold && python local_student.py distilled && python local_scope.py'
    y=r[DEV:]
    for v in ('main','alternate'):
        prior=ranks_of(p[v+'_'+BASE],g[DEV:])
        old.append(prior)
        row=describe(key,y,300,prior,v,'standalone all-catalog, no pretrained weights, not promoted',
                     cmd+' && python audit_local_index.py '+method,float(z['seconds']))
        row.update(baseline_version=BASE,baseline_r10=float((prior<=10).mean()),validation_queries=len(y),
                   git_commit=rev,train_seconds=float(z['train']) if 'train' in z else None,
                   gpu_peak_mib=float(z['peak']) if 'peak' in z and np.isfinite(z['peak']) else None,
                   fit_queries=N if method!='mined' else 0)
        rows.append(row)
        err.append((v,qids,prior,y))
    data.update(rows=rows,persistent=int(((y<=10)&(old[0]>10)&(old[1]>10)).sum()))
    np.savez(OUT/(key+'_errors.npz'),qids=qids,rank=y,main=old[0],alternate=old[1])
    update_experiments(rows)
    log_errors(key,err)
    line=(f"{key} dev {data['dev_hits']}/800, R10 {rows[0]['r10']:.5f}, R300 {rows[0]['r300']:.5f}, "
          f"vs v241 {rows[0]['new_hits']}/{rows[0]['lost_hits']} and {rows[1]['new_hits']}/{rows[1]['lost_hits']}, "
          f"persistent {data['persistent']}, vs control {data['comparison']}. No promotion.")
    with Path('EXPERIMENT_STATE.md').open('a',encoding='utf8') as f:f.write('\n'+line+'\n')
    report.write_text(json.dumps(data,indent=2)+'\n')
    print(line)

if __name__=='__main__':
    for arg in sys.argv[1:]:
        audit(arg)

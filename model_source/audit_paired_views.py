"""Evaluate only completed held predictions. No fitting, no test access."""
import json,subprocess,time
from pathlib import Path
import numpy as np
from local_postings import OUT,N,DEV
from retrieval_audit import describe,ranks_of,update_experiments
from audit_local_index import BASE,log_errors,difference
from audit_rank_disagreement import paired

ROOT=Path('outputs')
DEST=ROOT/'v271_views'
VIEWS=['main','alternate']

def panels():
    p=np.load(ROOT/'v241_cold_uncertainty/predictions.npz')
    z=np.load(OUT/'layout.npz')
    assert np.array_equal(p['qids'],z['qids'][-4000:])
    return z['qids'][-4000:],z['gold'][-4000:],{v:p[v+'_'+BASE] for v in VIEWS}

def report(name,pred,control,command,status,timings,extra=None):
    path=DEST/(name+'.json')
    if path.exists():return
    qids,g,base=panels()
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    rows=[];errors=[];deltas=[];joint=[];effects={}
    for v in VIEWS:
        r=pred[v]
        assert len(r)==4000 and r.min()>=0 and r.max()<50000
        assert (np.diff(np.sort(r,axis=1),axis=1)>0).all()
        y,b,c=[ranks_of(x,g) for x in [r,base[v],control[v]]]
        detail=difference(y,c)
        effects[v]=detail
        row=describe(name,y,r.shape[1],b,v,status,command,timings.get('seconds'))
        row.update(baseline_version=BASE,baseline_r10=float((b<=10).mean()),validation_queries=len(g),
                   git_commit=rev,train_seconds=timings.get('train'),gpu_peak_mib=timings.get('peak'),
                   changed_queries=int((r[:,:10]!=base[v]).any(1).sum()))
        if r.shape[1]==10:row.update(candidate_generation_failures=None,reranking_failures=None)
        rows.append(row)
        errors.append((v,qids,b,y))
        deltas.append((y<=10).astype('i')-(c<=10))
        joint.append((y<=10).astype('i')-(b<=10))
    info=dict(rows=rows,vs_control=effects,control_ci=paired(sum(deltas)),base_ci=paired(sum(joint)),
              timing=timings,other=extra)
    update_experiments(rows)
    log_errors(name,errors)
    text=name+' '+', '.join(f"{v} {row['r10']:.5f} vs v241 {row['new_hits']}/{row['lost_hits']}, control net {effects[v]['net']:+d}"
        for v,row in zip(VIEWS,rows))+f". Paired sum vs control {info['control_ci']}. {status}. No export."
    with open('EXPERIMENT_STATE.md','a',encoding='utf8') as f:f.write('\n'+text+'\n')
    path.write_text(json.dumps(info,indent=2))
    print(text,flush=True)

def dense():
    z=np.load(DEST/'vectors4.npz')
    y=np.load(OUT/'layout.npz')['gold'][N:]
    a=np.load(OUT/'mined.npz')['rank'][N:]
    b=z['rank']
    assert np.array_equal(z['ev'],np.arange(N,len(y)+N))
    diagnostic={}
    for k,s in [('dev',slice(0,DEV)),('held',slice(DEV,None))]:
        left,right=ranks_of(a[s],y[s]),ranks_of(b[s],y[s])
        diagnostic[k]=dict(at10=difference(right,left),outside_at300=int(((left>300)&(right<=300)).sum()),
            union_at300=int((np.minimum(left,right)<=300).sum()))
    report('v271_dense',dict.fromkeys(VIEWS,b[DEV:]),dict.fromkeys(VIEWS,a[DEV:]),
           'python paired_vectors.py && python audit_paired_views.py','independent task-only catalog',
           dict(train=float(np.load(DEST/'pretrain.npy')+z['train']),seconds=float(z['inference']),peak=float(z['peak'])),diagnostic)

if __name__=='__main__':dense()

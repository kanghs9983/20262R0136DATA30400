"""Frozen v278 baseline, paired product diagnostics and local-only measurement ledger."""
from pathlib import Path
import hashlib,json,time,subprocess
import numpy as np

ROOT=Path('outputs')
DIR=ROOT/'v286_fusion'
LOCAL=ROOT/'v257_local_index'
VEC=ROOT/'v271_views'
FRAG=ROOT/'v281_fragment'
VIEWS=('main','alternate')
CHAMP='v278_checked'
HEADS=('v119_cross_evidence','v121_full_cross_evidence')

def baseline():
    path=DIR/'baseline.npz'
    if not path.exists():
        from audit_stable_core import cold,checked,sources,check,panels
        from threadpoolctl import threadpool_limits
        with threadpool_limits(2):
            ids,g,base=panels()
            a,_,c,d=sources()
            stable,_,_=cold()
            pred,_=checked(stable,a,c,d)
            check(pred,g,base,[(24,5),(22,7)])
        assert [int((pred[v]==g[:,None]).any(1).sum()) for v in VIEWS]==[3380,3352]
        DIR.mkdir(exist_ok=True)
        np.savez(path,qids=ids,gold=g,**pred)
    return np.load(path)

def ranks(items,g):
    eq=items==g[:,None]
    return np.where(eq.any(1),eq.argmax(1)+1,100000)

def prior(v,ids):
    a,b=[np.load(ROOT/h/'predictions.npz') for h in HEADS]
    assert all(np.array_equal(ids,x['qids']) for x in (a,b))
    p=a[v+'_pool']
    assert np.array_equal(p,b[v+'_pool'])
    return p,a[v+'_probability'],b[v+'_probability']

def log(key,preds,cmd,status,timing,detail=None):
    from audit_local_index import log_errors,difference
    from retrieval_audit import describe,update_experiments
    from audit_rank_disagreement import paired
    path=DIR/(key+'.json')
    if path.exists():return
    a=baseline()
    ids,g=a['qids'],a['gold']
    rows=[];errors=[];deltas=[];stats={}
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    for v in VIEWS:
        p=preds[v]
        assert p.shape[0]==len(ids) and p.shape[1]>=10
        assert (np.diff(np.sort(p,1),axis=1)>0).all() and p.min()>=0 and p.max()<50000
        r,b=ranks(p,g),ranks(a[v],g)
        known=np.load(LOCAL/'witness.npz')[v+'_reference'][g]
        d=(r<=10).astype('i')-(b<=10)
        deltas.append(d)
        stats[v]=dict(all=difference(r,b),known=difference(r[known],b[known]),cold=difference(r[~known],b[~known]))
        row=describe(key,r,p.shape[1],b,v,status,cmd,timing.get('seconds'))
        row.update(baseline_version=CHAMP,baseline_r10=float((b<=10).mean()),validation_queries=len(ids),
            git_commit=sha,train_seconds=timing.get('train'),gpu_peak_mib=timing.get('peak'),
            changed_queries=int((np.sort(p[:,:10],1)!=np.sort(a[v],1)).any(1).sum()))
        if p.shape[1]==10:
            row.update(candidate_generation_failures=None,reranking_failures=None)
        rows.append(row)
        errors.append((v,ids,b,r))
    ci=paired(sum(deltas))
    data=dict(rows=rows,stats=stats,paired_ci=ci,details=detail,timing=timing)
    update_experiments(rows)
    log_errors(key,errors)
    text=key+' '+', '.join(f"{r['partition']} {r['r10']:.5f} +{r['new_hits']}/-{r['lost_hits']} net {r['delta_hits']:+d}" for r in rows)+f" vs v278. Paired sum CI {ci}. "+status
    with open('EXPERIMENT_STATE.md','a',encoding='utf8') as out:out.write('\n'+text+'\n')
    path.write_text(json.dumps(data,indent=2))
    print(text,flush=True)

def diagnose():
    a=baseline()
    ids,g=a['qids'],a['gold']
    cfg=json.loads(Path('releases/v278_checked/submission_check.json').read_bytes())
    assert hashlib.sha256(Path(cfg['submission']).read_bytes()).hexdigest()==cfg['sha256']['submission']
    diag={}
    for v in VIEWS:
        p,l,r=prior(v,ids)
        known=np.load(LOCAL/'witness.npz')[v+'_reference'][g]
        miss=ranks(a[v],g)>10
        model={'heads':np.take_along_axis(p,np.argsort(-l*r,1),1),
               'catalog':np.load(FRAG/'dual.npz')[v],'bank':np.load(VEC/'grounded.npz')[v],
               'dense':np.load(VEC/'vectors4.npz')['rank'][800:],
               'frag':np.load(FRAG/'search.npz')['rank'][-4000:],
               'tri':np.load(ROOT/'v231_three_evidence/predictions.npz')['blind']}
        diag[v]={}
        for status,m in [('known',known),('cold',~known)]:
            u=miss&m
            by={k:ranks(x,g) for k,x in model.items()}
            top=np.stack([y<=10 for y in by.values()])
            sub={k:[int((u&(y<=n)).sum()) for n in [1,10,50,300]]+
                 [int((u&(y<=10)&(top.sum(0)==1)).sum())] for k,y in by.items()}
            sub.update(miss=int(u.sum()),reach=int((u&top.any(0)).sum()))
            diag[v][status]=sub
            print(v,status,sub,flush=True)
    (DIR/'complement.json').write_text(json.dumps(diag,indent=2))

if __name__=='__main__':diagnose()

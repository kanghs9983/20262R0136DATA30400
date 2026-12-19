"""Score the task-only bank and a locked, non-deployable disagreement audit. No test scoring."""
import json,time,subprocess
import numpy as np
from local_reference_search import DEST,K
from audit_rank_disagreement import rule,paired
from audit_local_index import log_errors,BASE,OUT
from retrieval_audit import describe,ranks_of,update_experiments

def compare(anchor,local,known,reference,score):
    # Keep v266. Permit an additional source only on queries not already acted on.
    # If both independent first choices agree, allow a measured cold tail to yield.
    # For a one-source proposal require positive log odds and no measured contradiction.
    act,slot,offer=rule(anchor,local,known,True)
    incoming=reference[:,0]
    both=local[:,0]==incoming
    overlap=local==incoming[:,None]
    single=(score[:,0]>0)&(~overlap.any(1)|overlap[:,:10].any(1))
    unseen=~(anchor==incoming[:,None]).any(1)
    tail=anchor[:,5:]
    match=local[:,None,:]==tail[:,:,None]
    measured=match.any(2)
    priority=np.where(measured,match.argmax(2),300)
    direct=reference[:,None,:]==tail[:,:,None]
    directpos=np.where(direct.any(2),direct.argmax(2),K)
    refslot=known[tail]&(directpos>=10)&(priority>=10)
    cross=~known[tail]&measured&(priority>=10)&both[:,None]
    eligible=refslot|cross
    order=np.where(eligible,priority+refslot*400+directpos,-1)
    extra=~act&unseen&(both|single)&eligible.any(1)
    slots=np.where(extra,5+order.argmax(1),slot)
    return act|extra,slots,np.where(extra,incoming,offer),extra,both

def consensus(anchor,local,known,reference,score):
    """A unique shared top-ten witness, no learned threshold or extra slot."""
    previous,pos,offer,_,_=compare(anchor,local,known,reference,score)
    agreed=(local[:,:10,None]==reference[:,None,:10]).any(2)
    rows=np.arange(len(local))
    new=local[rows,agreed.argmax(1)]
    tail=anchor[:,5:]
    in_l=tail[:,:,None]==local[:,None,:]
    in_r=tail[:,:,None]==reference[:,None,:]
    left=np.where(in_l.any(2),in_l.argmax(2),local.shape[1])
    right=np.where(in_r.any(2),in_r.argmax(2),reference.shape[1])
    can=known[tail]&(left>=10)&(right>=10)
    extra=~previous&(agreed.sum(1)==1)&~(anchor==new[:,None]).any(1)&can.any(1)
    weakest=np.where(can,(left+1)*(right+1),-1).argmax(1)
    return previous|extra,np.where(extra,5+weakest,pos),np.where(extra,new,offer),extra,None

def run():
    z=np.load(DEST/'scores.npz')
    meta=np.load(OUT/'layout.npz')
    qids=meta['qids'][-4000:]
    challenger=np.load(OUT/'witness.npz')
    p=np.load('outputs/v241_cold_uncertainty/predictions.npz')
    assert np.array_equal(qids,p['qids'])
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    for tag in ['v268_direct','v269_agreement','v270_consensus']:
        path=DEST/(tag+'.json')
        if path.exists():continue
        rows=[];errors=[];diff=[];detail={}
        for v in ['main','alternate']:
            current=p[v+'_'+BASE]
            r=z[v]
            known=challenger[v+'_reference']
            assert known[r].all()
            start=time.perf_counter()
            fn=consensus if tag=='v270_consensus' else compare
            active,slots,item,extra,both=fn(current,challenger[v],known,r,z[v+'_score'])
            elapsed=time.perf_counter()-start
            g=meta['gold'][-4000:]
            old=ranks_of(current,g)
            direct=ranks_of(r,g)
            subset=known[g]
            assert subset.sum()==2000
            detail[v]=dict(reference_targets=2000,indexed_top1=int((direct==1).sum()),
                           indexed_top10=int((direct<=10).sum()),indexed_top64=int((direct<=K).sum()),
                           indexed_recall10=float((direct[subset]<=10).mean()))
            if tag=='v268_direct':
                new=direct
                width=K
                status='reference-only proxy, 18k eligible, paired denominator includes unavailable cold items'
                elapsed=float(np.load(DEST/f'{v}_eval.npz')['seconds'])+float(z['inference'])/2
            else:
                width=10
                status='offline comparison only, v241 on hold'
                new=old.copy()
                new[active&(slots+1==old)]=np.iinfo(np.int32).max
                good=active&(item==g)
                new[good]=slots[good]+1
                assert np.array_equal(new[old<=5],old[old<=5])
                detail[v].update(extra=int(extra.sum()),extra_both=int((extra&both).sum()) if both is not None else None,
                                 extra_new=int((extra&good).sum()),extra_lost=int((extra&(old<=10)&(new>10)).sum()))
            row=describe(tag,new,width,old,v,status,'python local_reference_search.py && python local_reference_rank.py && python audit_direct_memory.py',elapsed)
            row.update(git_commit=rev,validation_queries=len(g),baseline_version=BASE,baseline_r10=float((old<=10).mean()))
            if width==10:
                row.update(changed_queries=int(active.sum()),candidate_generation_failures=None,reranking_failures=None)
            else:
                row.update(train_seconds=float(z['train']),indexed_recall10=detail[v]['indexed_recall10'])
            diff.append((new<=10).astype(int)-(old<=10))
            rows.append(row)
            errors.append((v,qids,old,new))
        update_experiments(rows)
        log_errors(tag,errors)
        ci=paired(sum(diff))
        line=tag+' '+', '.join(f"{a['partition']} {a['r10']:.5f} {a['new_hits']}/{a['lost_hits']}" for a in rows)+f", sum CI {ci}. No export."
        print(line,detail)
        with open('EXPERIMENT_STATE.md','a',encoding='utf8') as f:f.write('\n'+line+'\n')
        path.write_text(json.dumps(dict(rows=rows,detail=detail,ci=ci),indent=2))

if __name__=='__main__':
    run()

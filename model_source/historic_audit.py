"""Counterfactual audit. No historical score enters a fit, query inference or test export."""
from pathlib import Path
import sys
import numpy as np
from historic_offer import file,source,sha,commit,FileLock,threadpool_limits
from frontier_audit import (R,V,F,rank,ci,describe,read,record,log_errors,update_experiments,ledger)
NAME='archive649_context_c117'
REPORT=F/(NAME+'.json')
CMD='python historic_offer.py && python historic_audit.py'
A=R/'v679_replay'
B=R/'v405_comparisons/v649_protected_origin.npz'

def accounting(old,items,price,offer):
    # Preserve log-odds spacings and the frozen buyer's number of movable seats.
    live=(items[:,:,None]==old[:,None,:]).any(2)
    assignment=np.argsort(~live,1,kind='stable')
    n=live.sum(1)
    benefit=np.take_along_axis(offer,assignment,1)
    order=np.argsort(-(price+benefit),1,kind='stable')
    chosen=np.take_along_axis(assignment,order,1)
    mask=np.zeros_like(live)
    np.put_along_axis(mask,chosen,np.arange(50)<n[:,None],axis=1)
    assert (mask.sum(1)==n).all()
    return mask&~live,live&~mask

def experiment(check):
    s=file('open')
    z=np.load(s)
    assert z['sig'].tolist()==source('open') and np.array_equal(z['q'],np.arange(4000))
    delta=z['delta']
    assert delta.shape==(4000,50000) and np.isfinite(delta).all()
    for tag in ('v401_overlap','v649_protected_origin'):
        cfg=read(Path('releases',tag,'submission_check.json'))
        assert sha(cfg['submission'])==cfg['sha256']['submission']
    receipts=read(A/'complete.json')
    ref=np.load(R/'v257_local_index/witness.npz')
    snapshot=dict(code=sha(Path(__file__)),offers=sha(s),lists=sha(B),scope='offline only')
    decisions={}
    for v in V:
        path=A/(v+'.npz')
        assert sha(path)==receipts[v]['sha256']
        a=np.load(path)
        old,p,k,post=(a[j] for j in ('final','p','known','post'))
        assert np.array_equal(old,np.load(B)[v])
        warm=ref[v+'_reference']
        assert np.array_equal(warm[p],k) and np.isfinite(post).all()
        assert p.shape==post.shape==k.shape==(4000,300)
        for cols in old,p:assert np.all(np.diff(np.sort(cols,1),axis=1)>0)
        ix=np.argsort(-np.where(k,-np.inf,post),1,kind='stable')[:,:50]
        items,price=[np.take_along_axis(t,ix,1) for t in (p,post)]
        assert not warm[items].any() and (np.diff(price,axis=1)<=0).all()
        move=np.take_along_axis(delta,items,1)
        args=(old,items,price,move)
        assert not any(x.any() for x in accounting(*args[:3],np.zeros_like(move)))
        add,drop=accounting(*args)
        assert np.all(add.sum(1)==drop.sum(1))
        for j in range(0,4000,173):
            chk=accounting(*(x[j:j+1] for x in args))
            assert np.array_equal(chk[0][0],add[j]) and np.array_equal(chk[1][0],drop[j])
        decisions[v]=(old,p,items,add,drop,warm,np.argsort(-post,1,kind='stable'))
    # Outcomes and training membership are opened after all turnover is fixed.
    layout=np.load(R/'v257_local_index/layout.npz')
    ids=layout['qids'][-4000:]
    gold=layout['gold']
    g=gold[-4000:]
    assert len(np.unique(ids))==len(np.unique(g))==4000 and not np.isin(g,gold[:-4000]).any()
    rows=[];errors=[];expected={};diff=[]
    for v,baseline in zip(V,(3472,3436),strict=True):
        old,p,items,add,drop,warm,order=decisions[v]
        ok=(old==g[:,None]).any(1)
        new=((items==g[:,None])&add).any(1)
        lost=((items==g[:,None])&drop).any(1)
        assert ok.sum()==baseline and not (ok&new).any() and not (lost&~ok).any()
        change=new.astype(int)-lost
        hit=ok.astype(int)+change
        assert not change[warm[g]].any()
        diff.append(change)
        pos=rank(g,np.take_along_axis(p,order,1))
        train=np.isin(items,gold[:15199])
        changed=add.any(1)
        bins=[0,10,20,50,300,1000000]
        groups=[]
        for a,b in zip(bins,bins[1:]):
            in_group=(pos>a)&(pos<=b)
            groups.append([int((x&in_group).sum()) for x in (~ok,new,lost)])
        summary=dict(base=int(ok.sum()),new=int(new.sum()),lost=int(lost.sum()),net=int(change.sum()),
                     hits=int(hit.sum()),r10=float(hit.mean()),changes=int(changed.sum()),ci=ci(change),
                     seats=int(add.sum()),old_fit_seats=[int((train&m).sum()) for m in (drop,add)],
                     by_post=groups)
        print(v,summary,flush=True)
        snapshot[v]=summary
        # Only membership of the last list is meaningful. No invented tie ranks.
        r0=rank(g,old)
        r1=r0.copy()
        r1[lost]=11
        # A new hit takes the outgoing incumbent's slot in stable exchange order.
        for i in np.where(new)[0]:
            vacancies=np.flatnonzero(np.isin(old[i],items[i,drop[i]]))
            r1[i]=1+vacancies[np.flatnonzero(items[i,add[i]]==g[i])[0]]
        assert np.array_equal(r1<=10,hit)
        row=describe(NAME,r1,10,r0,v,'Historical sensitivity only. No test inference.',CMD,
                     candidate_hit=ok|(p==g[:,None]).any(1))
        row.update(validation_queries=4000,baseline_version='v649_protected_origin',
                   git_commit=commit(),changed_queries=summary['changes'],
                   inference_seconds=float(z['seconds']),gpu_peak_allocated_mib=float(z['peak']))
        rows.append(row)
        errors.append((v,ids,r0,r1))
        expected[NAME,v]=ok,hit,ids
    snapshot['mean_ci']=ci(np.mean(diff,0))
    print('paired mean net interval',snapshot['mean_ci'])
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if REPORT.exists():assert read(REPORT)==snapshot
        else:
            assert not check
            update_experiments(rows)
            log_errors(NAME,errors)
            record(REPORT,snapshot)
    if check:ledger(expected,(NAME.encode(),))

if __name__=='__main__':
    with threadpool_limits(2):experiment('--verify' in sys.argv)

"""Append one locked training screen and its paired controls, without IDs in logs."""
import numpy as np
from pathlib import Path
from filelock import FileLock
from support_result import R,read,record,describe,digest,update_experiments,log_errors
from verify_marginal import ledger
from frontier_market import design,sha,commit

def register(*,out,key,scope,tags,q,ranks,width,notes,command,compute,peak,check):
    for tag in ['v401_overlap','v649_protected_origin']:
        a=read(Path('releases',tag,'submission_check.json'))
        assert digest(a['submission'])==a['sha256']['submission']
    g,_,tr,b,_=design()
    table=np.load(R/'v257_local_index/layout.npz')
    assert np.isin(q,tr[b[tr]!=0]).all() and len(np.unique(q))==len(q)
    assert np.array_equal(g[q],table['gold'][q])
    assert not np.intersect1d(g[q],table['gold'][-4800:]).size
    assert ranks.shape==(len(tags),len(q)) and (ranks>0).all()
    ids=table['qids'][q]
    rows=[];errors={};expect={}
    for name,r in zip(tags,ranks):
        label=key+name
        row=describe(label,r,width,ranks[0],scope,'inner training diagnostic, no deployment',command,compute)
        row.update(validation_queries=len(q),baseline_version=key+tags[0],git_commit=commit(),
                   gpu_peak_allocated_mib=peak)
        rows.append(row)
        errors[label]=[(scope,ids,ranks[0],r)]
        expect[label,scope]=(ranks[0]<=10).astype(int),(r<=10).astype(int),ids
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if out.exists():assert read(out)==notes
        else:
            assert not check
            update_experiments(rows)
            for label,log in errors.items():log_errors(label,log)
            record(out,notes)
    if check:ledger(expect,(key.encode(),))

"""Open outcomes after all frontier choices for the pilot/full arm are frozen."""
from pathlib import Path
from filelock import FileLock
import sys
import numpy as np
from frontier_select import (F,ROOT,target,freeze,TAGS,sha,base,slate,design,NAMES,V,threadpool_limits)
from outside_packet import JOIN
from support_result import (R,TARGET,read,record,digest,rank,ci,contrast,describe,
                            log_errors,update_experiments)
from verify_marginal import ledger

def access(r,t):
    return (r==t[:,None]).any(1)
def assess(mode,verify,*,path=target,tags=TAGS,name='frontier',cmd=None,screen=None,routes=NAMES,incumbent_pool=()):
    pilot=' --pilot' if mode=='pilot' else ''
    prefix=f'{name}_{mode}_'
    report=F/(prefix+'result.json')
    if cmd is None:
        cmd='python frontier_market.py; python frontier_packet.py; Colab frontier_t4.py; python frontier_fit.py'+pilot+'; python frontier_audit.py'+pilot
    for tag in ('v401_overlap','v649_protected_origin'):
        a=read(Path('releases',tag,'submission_check.json'))
        assert digest(a['submission'])==a['sha256']['submission']
    g,_,tr,b,_=design()
    z=np.load(path(mode))
    former=np.load(R/'v257_local_index/layout.npz')
    q=z['q'];p=z['candidates'];indices=z['where']
    assert z['tags'].tolist()==tags
    expected={'pilot':tr[b[tr]==0], 'repeat':tr[b[tr]!=0], 'all':tr}
    np.testing.assert_array_equal(q,expected[mode])
    y=g[q]
    assert not np.isin(y,former['gold'][-4800:]).any()
    assert np.array_equal(g[q],former['gold'][q])
    target_id=np.tile(y,2)
    ids=former['qids'][np.tile(q,2)]
    rows=[];errors={};expect={};out={'sha':sha(path(mode))}
    active=(p==y[:,None])&z['valid']
    out['union']=[int(active[:,:300].sum()),int(active[:,300:].sum()),int(active.sum())]
    print('catalog only',len(q),out['union'],flush=True)
    if screen is None:
        raw=np.stack([rank(y,a) for a in z['raw']])
        hits=(raw<=10).sum(1)
        out['alone']={}
        for j,tag in enumerate(tags[1:]):
            s=contrast((raw[j],z['raw'][j,:,:10]),(raw[0],z['raw'][0,:,:10]))
            s.update(r300=int((raw[j]<=300).sum()),outside=int(((raw[j]<=10)&active[:,300:].any(1)).sum()))
            out['alone'][tag]=s
        print('individual hits',hits.tolist(),flush=True)
    reachable=((np.tile(p,(2,1))==target_id[:,None])&z['eligible']).any(1)
    memory=access(np.load(TARGET)['proposed'][indices],target_id)
    extra=access(np.load(JOIN)['ids'][1,indices],target_id)
    shared=np.ones(len(ids),bool)
    allhits={}
    assert tuple(routes) in (tuple(NAMES),('race',))
    for n in routes:
        parent=np.load(slate(n))
        pos=parent['p'][indices];ok=~parent['k'][indices]
        vals=np.load(base.dest(n))['values'][0,indices]
        truth=(pos==target_id[:,None])&ok
        existing=access(pos,target_id)|extra|memory
        earlier=1+(np.where(ok,vals,-np.inf)>vals[np.arange(len(vals)),truth.argmax(1),None]).sum(1)
        earlier=np.where(truth.any(1),earlier,301)
        top=z[n]
        rs=np.stack([rank(target_id,t) for t in top])
        hit=(rs<=10).astype(int)
        cold=access(z[n+'_warm'],target_id)
        assert (hit[:,cold]==hit[0,cold]).all()
        assert not hit[0,~existing].any()
        warmhit=access(z[n+'_warm'],target_id)&(rs[0]<=10)
        for j,tag in enumerate(tags[1:],1):
            can_win=existing if tag in incumbent_pool else reachable|warmhit
            assert not hit[j,~can_win].any()
        shared&=(hit[0]==0)&(earlier>10)&(earlier<=50)
        allhits[n]=hit
        details={}
        for v,ix in zip(V,np.split(np.arange(len(ids)),2)):
            part={}
            for j,tag in enumerate(tags):
                a=contrast((rs[j,ix],top[j,ix]),(rs[0,ix],top[0,ix]))
                delta=hit[j,ix]-hit[0,ix]
                before=earlier[ix]
                a.update(recovery=[int(((delta>0)&(before>l)&(before<=u)).sum()) for l,u in
                    [(0,10),(10,20),(20,50),(50,300),(300,301)]],
                    lost_top5=int(((delta<0)&(before<=5)).sum()),net_per_edit=a['net']/max(1,a['edits']),
                    by_fold=[int(delta[b[q]==i].sum()) for i in np.unique(b[q])])
                part[tag]=a
                key=prefix+n+'_'+tag
                t0,t1=z['time'][j]
                elapsed=float(z['seconds'])+float(t1)
                eligible=existing if j==0 or tag in incumbent_pool else reachable|access(z[n+'_warm'],target_id)
                row=describe(key,rs[j,ix],10,rs[0,ix],v,'C21 reference fixed, training '+mode,cmd,
                    float(t0)+elapsed,candidate_hit=eligible[ix])
                row.update(git_commit=str(z['commit']),validation_queries=len(ix),changed_queries=a['changes'],
                    baseline_version=prefix+n+'_c21',train_seconds=float(t0),inference_seconds=elapsed,
                    gpu_peak_allocated_mib=float(z['peak']))
                rows.append(row)
                errors.setdefault(key,[]).append((v,ids[ix],rs[0,ix],rs[j,ix]))
                expect[key,v]=hit[0,ix],hit[j,ix],ids[ix]
            print(n,v,[(x['new'],x['lost'],x['net'],x['recovery'][2]) for x in part.values()],flush=True)
            details[v]=part
        details['paired']={k:ci((hit[j]-hit[0]).reshape(2,-1).mean(0)) for j,k in enumerate(tags)}
        details['vs_narrow']={k:ci((hit[j]-hit[2]).reshape(2,-1).mean(0)) for j,k in enumerate(tags)}
        out[n]=details
    multiple=len(routes)>1
    out['shared_11_50' if multiple else 'prior_11_50']=shared.reshape(2,-1).sum(1).tolist()
    recovered=shared&np.logical_and.reduce([allhits[n]>0 for n in routes])
    out['recovered_shared' if multiple else 'recovered_11_50']=recovered.reshape(len(tags),2,-1).sum(2).tolist()
    details=out['race']
    if screen is None:
        for tag in tags[3:]:
            change=[details[v][tag]['net'] for v in V]
            alone=out['alone'][tag]['net']
            narrow=sum(details[v]['narrow']['net'] for v in V)
            out['screen_'+tag]=bool(min(change)>0 or (sum(change)>=-20 and alone>=20 and sum(change)>narrow))
        out['advance']=any(out['screen_'+tag] for tag in tags[3:])
    else:out['advance']=bool(screen(out))
    print('mid',recovered.reshape(len(tags),2,-1).sum(2).tolist(),'advance',out['advance'],flush=True)
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if report.exists():assert read(report)==out
        else:
            assert not verify
            update_experiments(rows)
            for key,log in errors.items():log_errors(key,log)
            record(report,out)
    if verify:ledger(expect,(prefix.encode(),))

if __name__=='__main__':
    mode='pilot' if '--pilot' in sys.argv else 'all'
    check='--verify' in sys.argv
    with threadpool_limits(3):
        freeze(mode,check)
        assess(mode,check)

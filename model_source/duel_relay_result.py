"""Conditional likelihood and hit counts after the ticket allocation is locked."""
import sys
from pathlib import Path
from filelock import FileLock
import numpy as np
from scipy.special import logsumexp
from donor_tilt import R,V,ROUTES,slate,design,sha,combined,TAGS,PRIMARY,read
from duel_relay_route import D,EDGES,TAGS as NAMES,dest as out,proof,receipt,threadpool_limits
from whole_audit import rank,ci,record,describe,update_experiments,log_errors,digest,source,TARGET
from identity_probe import contrast
from donor_link import BASE
from donor_seats import ANCHOR

CMD='python duel_relay_words.py && python duel_relay_fit.py && python duel_relay_route.py && python duel_relay_result.py'
def run(verify):
    for name in ('v401_overlap','v649_protected_origin'):
        z=read(Path('releases',name,'submission_check.json'))
        assert digest(z['submission'])==z['sha256']['submission']
    g,_,tr,b,h=design()
    assert all(out(v).exists() for v in ROUTES)
    results={}; logs={};info=[]; wins=[]
    proposal=np.load(TARGET)['proposed']
    ids=np.load(R/'v257_local_index/layout.npz')['qids']
    costs=[np.load(EDGES),*[np.load(receipt(i)) for i in range(4)]]
    peak=max(float(a['peak']) for a in costs[1:])
    for name in ROUTES:
        a=np.load(out(name))
        assert a['proof'].tolist()==proof(name) and a['names'].tolist()==NAMES
        data=np.load(slate(name))
        q,p,k=[data[t] for t in ('q','p','k')]
        assert np.array_equal(a['q'],q) and np.array_equal(q,np.tile(tr,2))
        top=a['pred']
        assert np.array_equal(top[0],np.load(combined(name))['pred'][TAGS.index(PRIMARY)])
        assert (top[:,a['active']]==top[0,a['active']]).all()
        rr=np.stack([rank(g[q],v) for v in top])
        hit=(rr<=10).astype(int)
        wins.append(hit)
        correct=p==g[q,None]
        cold=(correct&~k).any(1)
        ok=correct.any(1)|(proposal==g[q,None]).any(1)
        assert (hit[:,~cold]==hit[0,~cold]).all()
        scores=a['values']
        order=np.load(ANCHOR if name=='race' else BASE)['orders'][-1]
        original=rank(g[q],np.take_along_axis(p,order,1))
        result={'sha':sha(out(name))}
        for v,ix in zip(V,np.split(np.arange(len(q)),2)):
            for j in range(8):
                u=ix[h[q[ix]]==j]
                bank=g[np.load(source(v,j))['bank']]
                assert (np.isin(top[:,u],bank)==a['active'][u]).all()
            rows={}
            t=ix[cold[ix]]
            target=correct[t].argmax(1)
            for m,label in enumerate(NAMES):
                z=contrast((rr[m,ix],top[m,ix]),(rr[0,ix],top[0,ix]))
                s=np.where(k[t],-np.inf,scores[m,t]).astype(float)
                z['nll']=float((logsumexp(s,1)-s[np.arange(len(t)),target]).mean())
                d=hit[m,ix]-hit[0,ix]
                z['fold_net']=[int(d[b[q[ix]]==i].sum()) for i in range(4)]
                z['came_from_mid']=int(((d>0)&(original[ix]>20)&(original[ix]<=50)).sum())
                z['new_ranks']=np.histogram(original[ix][d>0],[1,11,21,51,101,301])[0].tolist()
                z['lost6_10']=int(((d<0)&(rr[0,ix]>=6)).sum())
                z['exchanges']=int((~(top[m,ix,:,None]==top[0,ix,None,:]).any(-1)).sum())
                z['net_per_swap']=float(d.sum()/max(z['exchanges'],1))
                rows[label]=z
                key='duel_relay_'+name+'_'+label
                row=describe(key,rr[m,ix],10,rr[0,ix],v,'training OOF lexical challenges at fixed graph seats',
                             CMD,float(a['seconds'])+sum(float(x['seconds']) for x in costs),
                             candidate_hit=ok[ix])
                row.update(git_commit=str(a['commit']),validation_queries=len(ix),changed_queries=z['changes'],
                           gpu_peak_allocated_mib=max(peak,float(a["peak"])),baseline_version='duel_relay_'+name+'_combined')
                info.append(row)
                logs.setdefault(key,[]).append((v,ids[q[ix]],rr[0,ix],rr[m,ix]))
            result[v]=rows
            print(name,v,[(r['new'],r['lost'],r['net'],r['came_from_mid'],round(r['nll'],5))
                          for r in rows.values()],flush=True)
        result['ci_vs']={label:ci((hit[-1]-x).reshape(2,-1).mean(0))
                         for label,x in zip(NAMES[:-1],hit[:-1])}
        print(name,result['ci_vs'],flush=True)
        results[name]=result
    ca,cb=wins
    outmask=(ca[0]==0)&(cb[0]==0)&cold
    results['shared_new']=((ca[-1]>ca[0])&(cb[-1]>cb[0])).reshape(2,-1).sum(1).tolist()
    results['shared_lost']=((ca[-1]<ca[0])&(cb[-1]<cb[0])).reshape(2,-1).sum(1).tolist()
    results['both_missed']=outmask.reshape(2,-1).sum(1).tolist()
    for name,anchor in zip(ROUTES,(ANCHOR,BASE)):
        data=np.load(slate(name))
        order=np.load(anchor)['orders'][-1]
        initial=rank(g[q],np.take_along_axis(data['p'],order,1))
        results[name]['shared_missed_by_rank']=[np.histogram(x[sel],[1,11,21,51,101,301])[0].tolist()
            for x,sel in zip(np.split(initial,2),np.split(outmask,2))]
    results['advance']=all(
        all(z[v]['duel']['net']>=20 and z[v]['duel']['came_from_mid']>=5 and
            z[v]['duel']['nll']<min(z[v][w]['nll'] for w in NAMES[:-1]) for v in V)
        and min(val[0] for val in z['ci_vs'].values())>0 for z in [results[n] for n in ROUTES])
    file=D/'result.json'
    with FileLock(str(R/'v405_comparisons/paired.lock')):
        if file.exists():assert read(file)==results
        else:
            assert not verify
            update_experiments(info)
            for key,rows in logs.items():log_errors(key,rows)
            record(file,results)
    print('both missed',results['both_missed'],'advance',results['advance'])

if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

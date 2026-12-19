"""Score all prelocked lists. The labels become available only here."""
import sys
import numpy as np
from graph_full_run import (FILE,ROOT,TAGS,CORES,PRIMARY,weights,base,common_mass,
    R,SOURCE,ADDED,sources,sha,read,design,preserve,threadpool_limits,GLOCK)
from arena_eval import ledger,metric,VIEWS,ci
from scope_decision import record
from strong_match import rank

CMD='python graph_full.py && python graph_full_run.py && python graph_full_eval.py'

def run(verify=False):
    data=np.load(FILE)
    dst=ROOT/'result.json'
    assert data['sources'].tolist()==sources()
    assert data['cores'].tolist()==CORES and data['tags'].tolist()==TAGS
    src=np.load(SOURCE)
    q,p,k=[src[t] for t in ('q','p','k')]
    assert np.array_equal(q,data['q'])
    g,_,tr,b,_=design()
    gold=g[q]
    orders=data['orders']
    raw=data['raw']
    for i in range(4):
        rows=b[q]==i
        for j,v in enumerate(base(i,q[rows],p[rows])):
            old,keep,live=orders[j,1:,rows,:].transpose(1,0,2)
            z=raw[j,rows]
            known=k[rows]
            assert np.array_equal(old,np.argsort(-v,axis=1,kind='stable'))
            assert np.array_equal(keep,preserve(v,known,z))
            expected=np.argsort(-common_mass(v,known,z),axis=1,kind='stable')
            assert np.array_equal(live,expected)
            # Joint selection may change counts but is not allowed to change
            # the relative order of warm products.
            def warm(order):return order[np.take_along_axis(known,order,1)]
            assert np.array_equal(warm(live),warm(old))
    pos=p==gold[:,None]
    status=np.where(pos.any(1),(pos&k).any(1).astype(int),-1)
    groups=dict(zip(VIEWS,np.split(np.arange(len(q)),2)))
    full={'source':sha(FILE)}
    pooled=np.load(GLOCK)
    for j,key in enumerate(CORES):
        o=orders[j]
        assert (np.sort(o,axis=2)==np.arange(300)).all()
        top=np.take_along_axis(p[None],o[:,:,:10],2)
        ranks=np.stack([rank(gold,np.take_along_axis(p,z,1)) for z in o])
        assert np.array_equal(ranks[0],np.load(R/'window_learning/sibling_race.npz')['r'][-1])
        hit=(ranks<=10).astype(int)
        prev=(np.take_along_axis(pos,pooled['orders'][0,2,:,:10],1)).any(1)
        check=read(GLOCK.parent/'outcome.json')
        assert [int(prev[idx].sum()) for idx in groups.values()]==[check['race'][v]['pooled']['hits'] for v in VIEWS]
        new={}
        decisions=np.take_along_axis(k[None],o[:,:,:10],2).sum(2)
        for view,idx in groups.items():
            rows=metric(ranks,top,0,idx,status)
            for m,r in enumerate(rows):
                r['vs_full']=[int((hit[m,idx]>hit[1,idx]).sum()),int((hit[m,idx]<hit[1,idx]).sum())]
                r['vs_pooled']=[int((hit[m,idx]>prev[idx]).sum()),int((hit[m,idx]<prev[idx]).sum())]
                r['beyond50']=int((hit[m,idx]&~pos[idx,:50].any(1)).sum())
                r['slot_changes']=int((decisions[m,idx]!=decisions[1,idx]).sum())
                r['fold_net']=[int((hit[m,t]-hit[0,t]).sum()) for i in range(4) for t in [idx[b[q[idx]]==i]]]
            assert not rows[2]['slot_changes']
            print(key,view,[(a['new'],a['lost'],a['net'],a['by_rank_n_gain_loss']['21'][1],
                            a['beyond50'],a['vs_full']) for a in rows],flush=True)
            new[view]=dict(zip(TAGS,rows))
        new['ci']={n:ci((hit[3]-ref).reshape(2,-1).mean(0)) for n,ref in
                   zip(TAGS[:3]+['pooled'],[hit[0],hit[1],hit[2],prev])}
        print(key,new['ci'])
        full[key]=new
        if not verify:
            ledger.D=ROOT
            ledger.register('graph_full_'+key,CMD,str(data['commit']),TAGS,q,ranks,top,
                groups,[0]*len(TAGS),float(data['times'].sum()+np.load(ADDED)['seconds']),float(data['peak']))
    main=full[PRIMARY]
    full['advance']=all(main[v]['joint']['net']>=20 and
        main[v]['joint']['by_rank_n_gain_loss']['21'][1]>=5 for v in VIEWS) and all(
        main['ci'][n][0]>0 for n in ['sibling_map','full','pooled'])
    if dst.exists():assert full==read(dst)
    else:
        assert not verify
        record(dst,full)
    print('advance',full['advance'])

if __name__=='__main__':
    with threadpool_limits(3):run('--verify' in sys.argv)

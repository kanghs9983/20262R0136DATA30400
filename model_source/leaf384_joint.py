"""Locked first block. Integrate the 384-token sibling model and unseen-item buyer transfer."""
from pathlib import Path
import sys,time
import torch
from torch import nn
import numpy as np
from leaf384_head import ARMS,KEY,LAB
from leaf384_choice import (PRE,PRI,P,ROOT,F,data,file,partition,design,sha,commit,save,cache,
                            blocks,source,measure,choose,rank,contrast,ci,read,record,register,
                            TAU,threadpool_limits)

STEM='full_leaf_pair'
NAMES=['joint','long',*ARMS]
def run(check):
    tic=time.perf_counter()
    torch.set_num_threads(2)
    z=np.load(P)
    frozen=np.load(PRE)
    prior=np.load(PRI)
    a=np.load(cache(0))
    loc,idx=blocks()[0]
    where=np.sort(loc)
    assert a['source'].tolist()==source() and np.array_equal(a['rows'],loc) and np.array_equal(a['ids'],idx)
    tr,q=partition(2)
    np.testing.assert_array_equal(q,z['q'])
    g=design()[0]
    assert not np.isin(np.load(LAB)['target'],g).any()
    doc=np.zeros((50000,1024),'f')
    doc[idx]=a['x']
    heads=[frozen['review'][where]]
    x=torch.tensor(data(tr)[q[where]])
    refs=[sha(v) for v in (Path(__file__),cache(0),PRE,PRI,P,LAB)]
    for key in ARMS:
        ck=ROOT/(KEY+key+'.pt')
        params=torch.load(ck,map_location='cpu',weights_only=True)
        assert params['source']==[sha(v) for v in (Path('leaf384_head.py'),LAB,P,PRE,PRI,file(2),Path('leaf384_new.py'))]
        net=nn.Sequential(nn.Linear(1024,64,bias=False),nn.Linear(64,1024,bias=False))
        net.load_state_dict(params['weights'])
        with torch.inference_mode():
            heads.append(torch.nn.functional.normalize(x+net(x),dim=2).mean(1).numpy())
        refs.append(sha(ck))
    tops=[]
    for k in range(2):
        p=z['p'][k,where]
        live=z['alive'][k,where]
        assert np.isin(p[live],idx).all()
        cap=z['cap'][k,where]
        original=prior['top'][k,-1,where]
        base=frozen['base'][k,where]
        values=[np.where(live,base,-np.inf)]
        for x1 in heads:
            new=TAU*measure(x1,doc,p)
            delta=frozen['w'][k,where,None]*(new-frozen['evidence'][k,where])
            values.append(np.where(live,base+delta,-np.inf))
        top=choose(original,p,cap,np.stack(values))
        for j in range(0,len(p),163):
            sample=choose(original[j:j+1],p[j:j+1],cap[j:j+1],np.stack(values)[:,j:j+1])
            np.testing.assert_array_equal(sample,top[:,j:j+1])
        tops.append(top)
    top=np.stack(tops)
    out=ROOT/(STEM+'.npz')
    hold=q[where]
    assert len(hold)==960
    if out.exists():
        old=np.load(out)
        assert old['proof'].tolist()==refs
        np.testing.assert_array_equal(old['top'],top)
        np.testing.assert_array_equal(old['q'],hold)
    else:
        assert not check
        save(out,top=top,q=hold,proof=refs,commit=commit(),seconds=time.perf_counter()-tic)
    summary=dict(seal=sha(out))
    changes=[]
    for k,v in enumerate(('race_main','race_alternate')):
        r=np.stack([rank(g[hold],slate) for slate in top[k]])
        changes.append((r<=10).astype(int)-(r[:1]<=10))
        pair=lambda j:(r[j],top[k,j])
        info={}
        for j,name in enumerate(NAMES):
            value=contrast(pair(j),pair(0))
            value.update(vs_long=contrast(pair(j),pair(1)),vs_real=contrast(pair(j),pair(2)),
                         r10=float((r[j]<=10).mean()))
            info[name]=value
        summary[v]=info
        print(v,[(m['hits'],m['new'],m['lost'],m['net'],m['changes']) for m in info.values()],flush=True)
        register(out=F/(STEM+'_'+v+'.json'),key=STEM+'_'+v+'_',scope='train_'+v,tags=NAMES,
                 q=hold,ranks=r,width=10,notes={'sha':summary['seal'],'result':info},
                 command='python leaf384_joint.py',compute=float(np.load(out)['seconds']),peak=None,check=check)
    changes=np.stack(changes)
    assert (np.abs(changes).sum(0)<=1).all()
    net=changes.sum(0)
    summary['full_vs']={key:ci(net[-1]-net[j]) for j,key in enumerate(NAMES[:-1])}
    dest=F/(STEM+'.json')
    if dest.exists():assert read(dest)==summary
    else:
        assert not check
        record(dest,summary)
    print(summary['full_vs'],flush=True)
if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

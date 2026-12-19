"""Transfer new-product pseudo labels to the buyer side, keep all C143 prices unchanged."""
from pathlib import Path
import sys,time
import numpy as np
import torch
import torch.nn.functional as op
from torch import nn
from leaf384_new import LAB
from leaf384_data import P,ROOT,guard,sha,commit,save,partition,design,PRI,threadpool_limits
from leaf384_choice import choose,PRE,TAU,data,file,measure,rank,contrast,register,record,read,F,ci
from donor_reader import checkpoint

ARMS=['real','permuted','expanded']
KEY='leaf_new_'
CMD='python leaf384_new.py && python leaf384_head.py'

def train(mode,model,rows,leaf,users,doc,ns):
    torch.manual_seed(304149)
    rng=np.random.default_rng(304149)
    cls=np.unique(leaf[:ns] if mode=='real' else leaf)
    groups=[]
    buyers=np.arange(len(rows))
    for k in cls:
        ids=np.where(leaf==k)[0]
        if mode=='real':ids=ids[ids<ns]
        elif mode=='permuted':
            tail=ids[ids>=ns]
            buyers[tail]=np.roll(tail,1)
        if len(ids)>1:groups.append(ids)
    plan=sorted(groups,key=len)
    optim=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02)
    start=time.perf_counter()
    for epoch in range(4):
        guard()
        for step in rng.permutation((len(plan)+15)//16):
            chunks=plan[16*step:16*step+16]
            ix=np.concatenate(chunks)
            live=leaf[ix,None]==leaf[ix][None]
            v=users[buyers[ix]]
            q=op.normalize(v+model(v),dim=-1)
            s=TAU*(q@doc[rows[ix]].T)
            logits=s.masked_fill(~torch.tensor(live)[:,None,:],-1.e6)
            target=torch.arange(len(ix)).repeat_interleave(5)
            loss=op.cross_entropy(logits.flatten(0,1),target)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            assert torch.isfinite(nn.utils.clip_grad_norm_(model.parameters(),2.))
            optim.step()
    print('trained',mode,sum(map(len,plan)),round(time.perf_counter()-start,2),flush=True)
    return time.perf_counter()-start

def run(check):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    a=np.load(LAB)
    z=np.load(P)
    frozen=np.load(PRE)
    old=np.load(PRI)
    refs=[sha(x) for x in [Path(__file__),LAB,P,PRE,PRI,file(2),Path('leaf384_new.py')]]
    assert a['sig'][0]==sha(P) and a['sig'][1]==sha(Path('leaf384_new.py'))
    fit,q=partition(2)
    g=design()[0]
    assert np.array_equal(q,z['q']) and np.array_equal(q,frozen['q'])
    rows=np.r_[g[fit],a['target']]
    leaf=np.r_[a['gold_leaf'],a['leaf']]
    assert len(np.unique(rows))==len(rows) and not np.isin(rows,g[q]).any()
    raw=data(fit)
    users=torch.tensor(np.concatenate([raw[fit],a['buyers']]))
    doc=torch.from_numpy(np.load(file(2))['v'])
    y=torch.tensor(raw[q])
    active=[frozen['review']]
    costs=[]
    for mode in ARMS:
        torch.manual_seed(304149)
        model=nn.Sequential(nn.Linear(1024,64,bias=False),nn.Linear(64,1024,bias=False))
        nn.init.zeros_(model[1].weight)
        ck=ROOT/(KEY+mode+'.pt')
        if not ck.exists():
            assert not check
            elapsed=train(mode,model,rows,leaf,users,doc,len(fit))
            checkpoint(ck,weights=model.state_dict(),source=refs,elapsed=elapsed,commit=commit())
        weights=torch.load(ck,map_location='cpu',weights_only=True)
        assert weights['source']==refs
        model.load_state_dict(weights['weights'])
        costs.append(weights['elapsed'])
        with torch.no_grad():
            v=op.normalize(y+model(y),dim=-1).mean(1)
            test=op.normalize(y[:1].flip(1)+model(y[:1].flip(1)),dim=-1).mean(1)
            torch.testing.assert_close(v[:1],test)
            active.append(v.numpy())
    views=['race_main','race_alternate']
    gallery=doc.numpy()
    trial=[]
    start=time.perf_counter()
    for k in range(2):
        p=z['p'][k]
        s=frozen['base'][k]
        mask=z['alive'][k]
        s0=TAU*measure(active[0],gallery,p)
        np.testing.assert_allclose(s0,frozen['evidence'][k],atol=1.e-5)
        values=[]
        for vec in active:
            move=(TAU*measure(vec,gallery,p)-s0)*frozen['w'][k,:,None]
            values.append(np.where(mask,s+move,-np.inf))
        top=choose(old['top'][k,-1],p,z['cap'][k],np.stack(values))
        trial.append(top)
    dest=ROOT/'new_label_choices.npz'
    now=np.stack(trial)
    if dest.exists():
        prior=np.load(dest)
        np.testing.assert_array_equal(now,prior['top'])
        assert prior['source'].tolist()==refs
    else:
        assert not check
        save(dest,q=q,top=now,source=refs,seconds=time.perf_counter()-start,commit=commit())
    labels=['joint',*ARMS]
    delta=[]
    notes=dict(seal=sha(dest),new_products=len(a['target']),seconds=costs)
    for k,view in enumerate(views):
        r=np.stack([rank(g[q],t) for t in now[k]])
        delta.append((r<=10).astype(int)-(r[:1]<=10))
        table={}
        for j,label in enumerate(labels):
            fn=lambda i:(r[i],now[k,i])
            val=contrast(fn(j),fn(0))
            val['vs_gold']=contrast(fn(j),fn(1))
            table[label]=val
        print(view,[(n['hits'],n['new'],n['lost'],n['net'],n['changes']) for n in table.values()],flush=True)
        notes[view]=table
        register(out=F/(KEY+view+'.json'),key=KEY+view+'_',scope='train_'+view,tags=labels,q=q,
                 ranks=r,width=10,notes={'result':table,'sha':notes['seal']},command=CMD,
                 compute=sum(costs)+float(np.load(dest)['seconds']),peak=None,check=check)
    totals=np.stack(delta).sum(0)
    notes['comparison']={name:ci(totals[-1]-totals[j]) for j,name in enumerate(labels[:3])}
    print('new-label paired intervals',notes['comparison'],flush=True)
    report=F/(KEY+'decision.json')
    if report.exists():assert read(report)==notes
    else:
        assert not check
        record(report,notes)

if __name__=='__main__':
    with threadpool_limits(2):run('--verify' in sys.argv)

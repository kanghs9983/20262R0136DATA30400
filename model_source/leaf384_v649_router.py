"""Calibrate a conditional mixture of the existing E5 heads on internal products."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit, softmax

import leaf384_v649_guard as guard
from endpoint_trial import task

old = guard.previous
LABEL = 'leaf384_e5_reliability_router'
OUT = old.DIR / (LABEL+'.npz')
REPORT = old.F / (LABEL+'.json')


def probability(price, live, seats, adjustment):
    s = np.where(live,price+adjustment,-np.inf)
    s[seats==0,0] = 0
    return softmax(s,axis=1)


def inputs(price, live, seats, a, b):
    neutral = probability(price,live,seats,0.)
    real = probability(price,live,seats,a)
    pseudo = probability(price,live,seats,b)
    def entropy(p):
        return -(p*np.log(np.maximum(1.e-20,p))).sum(1)
    signals = np.column_stack([
        np.ones(len(seats)),
        entropy(real)-entropy(pseudo),
        pseudo.max(1)-real.max(1),
        np.abs(pseudo-neutral).sum(1)-np.abs(real-neutral).sum(1),
        seats / 10.,
    ])
    return signals, real, pseudo


def regress(x,a,b):
    s=x.std(0).clip(.05)
    s[0]=1.
    z=x/s
    def loss(w):
        weight=expit(z@w)
        diff=b-a
        mix=(a+weight*diff).clip(1.e-15)
        objective=float(-np.log(mix).sum()+8.*np.square(w).sum())
        derivative=(-diff*weight*(1.-weight)/mix)@z+16.*w
        return objective,derivative
    fit=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    assert fit.success and np.isfinite(fit.x).all()
    return fit.x/s


def mixed(signals,real,pseudo,weight):
    w=expit(signals@weight)
    return real*(1-w[:,None])+pseudo*w[:,None]


def learn(gallery,present):
    ds=task(2)
    fit,q=old.e5.partition(2)
    np.testing.assert_array_equal(ds['q'],q)
    parent=np.load(old.c150.PRE)
    z=np.load(old.c150.P)
    before=np.load(old.c150.PRI)['top'][:2,-1]
    real,pseudo=old.e5.load_heads(old.c150.data(fit)[q])
    gold=old.c150.design()[0][q]
    training=[]
    for k in range(2):
        pool=z['p'][k]; live=z['alive'][k]; seats=z['cap'][k]
        assert present[pool[live]].all()
        price=parent['base'][k]
        central=parent['evidence'][k]
        scale=parent['w'][k,:,None]
        r,p=(scale*(old.c150.TAU*old.c150.measure(h,gallery,pool)-central) for h in (real,pseudo))
        feat,a,b=inputs(price,live,seats,r,p)
        label=(pool==gold[:,None])&live
        assert (label.sum(1)<=1).all()
        sure=label.any(1)
        training.append((feat,a,b,label,sure,price,live,seats,pool))
    development=[]
    folds=ds['fold']
    def train_from(allowed):
        blocks=[]
        for x,a,b,y,active,*_ in training:
            use=active&allowed
            blocks.append((x[use],a[use][y[use]],b[use][y[use]]))
        return regress(*[np.concatenate(values) for values in zip(*blocks)])
    predictions=np.zeros((2,len(q),10),dtype=int)
    for h in np.unique(folds):
        part=folds==h
        w=train_from(~part)
        for k,(feat,a,b,_,_,price,live,seats,p) in enumerate(training):
            mix=mixed(feat[part],a[part],b[part],w)
            with np.errstate(divide='ignore'):
                s=np.log(mix)
            s=np.where(live[part],s,-np.inf)
            predictions[k,part]=old.decide(before[k,part],p[part],s,live[part],seats[part],np.zeros_like(s))
    for k,v in enumerate(old.V):
        d=(predictions[k]==gold[:,None]).any(1)
        h=(before[k]==gold[:,None]).any(1)
        development.append([int(h.sum()),int(d.sum()),int((d&~h).sum()),int((~d&h).sum())])
    weight=train_from(np.ones(len(q),dtype=bool))
    print('internal held rows',development,'frozen router weights',weight.round(4).tolist(),flush=True)
    return weight,development


def freeze(verify):
    start=time.perf_counter()
    old.e5.release.anchors()
    docs,seen=guard.cached_gallery()
    coeff,dev=learn(docs,seen)
    x,_=guard.buyers()
    original=x.mean(1)
    real,pseudo=old.e5.load_heads(x)
    short=np.load(old.c150.file(2))['v']
    tau=old.c150.TAU*float(np.load(old.RESULT)['coefficient'])
    groups,paths=old.archive()
    prediction=[]
    for before,p,price,live,seats,reference in groups:
        assert seen[p[live]].all()
        norm=old.c150.measure(original,short,p)
        a,b=(tau*(old.c150.measure(h,docs,p)-norm) for h in (real,pseudo))
        feat,real_prob,pseudo_prob=inputs(price,live,seats,a,b)
        with np.errstate(divide='ignore'):
            score=np.log(mixed(feat,real_prob,pseudo_prob,coeff))
        score=np.where(live,score,-np.inf)
        slate=old.decide(before,p,score,live,seats,np.zeros_like(score))
        assert np.array_equal(reference[slate],reference[before])
        prediction.append(slate)
    proof=[old.c150.sha(p) for p in (Path(__file__),old.RESULT,old.c150.PRE,old.CK,*paths,
                        *[old.c150.ROOT/f'{old.e5.KEY}{m}.pt' for m in ('real','expanded')])]
    data=dict(top=np.stack(prediction),weight=coeff,dev=dev,source=proof)
    if OUT.exists():
        saved=np.load(OUT)
        for k,v in data.items():np.testing.assert_array_equal(saved[k],v)
    else:
        assert not verify
        old.c150.save(OUT,**data,seconds=time.perf_counter()-start,commit=old.c150.commit())


def audit(verify):
    read=np.load(OUT)
    layout=np.load(old.R/'v257_local_index/layout.npz')
    g, q=(layout[k][-4000:] for k in ('gold','qids'))
    base=np.load(old.B)
    reference=np.load(old.RESULT)['top']
    expected,rows,errors={},[],[]
    notes=dict(seal=old.c150.sha(OUT),calibration=read['dev'].tolist())
    changes=[]
    for i,v in enumerate(old.V):
        o=base[v];k=read['top'][i]
        old_rank,rank=[old.rank(g,t) for t in (o,k)]
        earlier=old.rank(g,reference[i])
        difference=(rank<=10).astype(int)-(earlier<=10)
        changes.append(difference)
        measured=old.c150.contrast((rank,k),(old_rank,o))
        measured.update(vs_expanded=int(difference.sum()),ci_vs_expanded=old.ci(difference))
        notes[v]=measured
        print(v,measured,flush=True)
        row=old.describe(LABEL,rank,10,old_rank,v,'internal-trained E5 selector, v649 archive',f'python {Path(__file__).name}',float(read['seconds']))
        row.update(validation_queries=len(q),baseline_version='v649_protected_origin',git_commit=str(read['commit']))
        rows.append(row)
        errors.append((v,q,old_rank,rank))
        expected[LABEL,v]=(old_rank<=10,rank<=10,q)
    notes['paired_vs_expanded']=old.ci(np.mean(changes,axis=0))
    print('paired net vs expanded',notes['paired_vs_expanded'],flush=True)
    with old.e5.complete.original.FileLock(str(old.R/'v405_comparisons/paired.lock')):
        if REPORT.exists():assert old.read(REPORT)==notes
        else:
            assert not verify
            old.update_experiments(rows)
            old.log_errors(LABEL,errors)
            old.record(REPORT,notes)
    if verify:old.ledger(expected,((LABEL+',').encode(),))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    with old.c150.threadpool_limits(3):
        freeze(args.verify)
        audit(args.verify)

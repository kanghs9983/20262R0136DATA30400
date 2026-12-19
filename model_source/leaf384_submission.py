"""Run only official test inference for the frozen v649 E5 comparisons."""
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from check_submission import check
from leaf384_v649_guard import consensus
import leaf384_v649 as base
import leaf384_v649_guard as guard
import leaf384_v649_router as router
from leaf384_data import OFF, events, verify
from main import submit
from time_penalty import dates, penalty, FORECAST
from v04_rival_fusion import read_anchors

DATA=Path('data')
OFFICIAL=Path('outputs/v649_official')
CANDIDATES=Path('outputs/v571_official/positions.npz')
RECEIPT=Path('releases/v649_protected_origin/submission_check.json')
CACHE=base.DIR/'official_e5_choices.npz'
KEYS=('expanded','mean','router','agreement','calendar')


def source():
    artifacts=(Path(__file__),OFFICIAL/'predictions.npz',OFFICIAL/'post_649.npz',CANDIDATES,RECEIPT,
               base.CK,base.RESULT,router.OUT,FORECAST,OFF/'inputs.npz',
               DATA/'test_queries.json',DATA/'catalog.json',
               *[base.c150.ROOT/f'{base.e5.KEY}{m}.pt' for m in ('real','expanded')])
    return [base.c150.sha(p) for p in artifacts]


def inputs():
    cfg=base.read(RECEIPT)
    original=Path(cfg['submission'])
    assert base.c150.sha(original)==cfg['sha256']['submission']
    rows=base.e5.release.records('test_queries.json')
    tests=np.array([r['query_id'] for r in rows])
    catalog=np.array([r['item_id'] for r in base.e5.release.records('catalog.json')])
    assert len(tests)==len(np.unique(tests))==19858 and len(catalog)==len(np.unique(catalog))==50000
    raw=np.load(OFFICIAL/'predictions.npz')
    src=np.load(OFFICIAL/'post_649.npz')
    origin=np.load(CANDIDATES)
    for z in (raw,src,origin):
        np.testing.assert_array_equal(z['qids'],tests)
        np.testing.assert_array_equal(z['p'],raw['p'])
    final=raw['final']
    np.testing.assert_array_equal(final,read_anchors(original,tests,catalog))
    z=np.load(OFF/'inputs.npz')
    np.testing.assert_array_equal(z['qids'],tests)
    known=origin['known']
    items=raw['p']
    post=src['x']
    assert np.isfinite(post).all() and known.dtype==bool
    return rows,tests,catalog,final,items,post,known,z['individual']


def windows(rows,cached):
    tokenizer=Tokenizer.from_file(str(verify()/'tokenizer.json'))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    prefix=tokenizer.encode('query: ').ids[:-1]
    assert len(prefix)==3 and cached.shape==(5*len(rows),96)
    tokens=np.zeros_like(cached)
    tokens[:,:3]=prefix
    for start in range(0,len(rows),200):
        fragments=[review['text'] for row in rows[start:start+200] for review in row['reviews']]
        for i,token in enumerate(tokenizer.encode_batch(fragments,add_special_tokens=False),5*start):
            ids=[n for n in token.ids if n>103][:92]
            tokens[i,3:3+len(ids)]=ids
            tokens[i,3+len(ids)]=102
    repairs=np.flatnonzero((tokens!=cached).any(1))
    return tokens,repairs


@torch.inference_mode()
def buyer_vectors(rows,cached):
    x=events('individual',5*len(rows))
    current,changes=windows(rows,cached)
    print('official review windows to repair',len(changes),flush=True)
    if len(changes):
        net=base.setup()
        probe=np.setdiff1d(np.arange(len(x)),changes)[:8]
        replay=base.embed(net,base.batch(current,probe),False).cpu().numpy()
        assert (x[probe]*replay).sum(1).min()>.9999
        for j in range(0,len(changes),16):
            if j%640==0:
                base.e5.complete.original.pause()
            ix=changes[j:j+16]
            x[ix]=base.embed(net,base.batch(current,ix),False).cpu().numpy()
    fit,_=base.e5.partition(2)
    x-=base.individual_training()[0][fit].mean((0,1))
    x/=np.linalg.norm(x,axis=1,keepdims=True).clip(1.e-7)
    torch.cuda.empty_cache()
    return x.reshape(len(rows),5,1024)


def calendar(rows,final,items,post,known,seats):
    current=(items[:,:,None]==final[:,None,:]).any(2)
    code=np.where(known[items],2,np.where(current,0,1))
    index=np.lexsort((-post,code),axis=1)[:,:42]
    p=np.take_along_axis(items,index,axis=1)
    live=(~known[p])&(np.arange(p.shape[1])<seats[:,None]+32)&(seats[:,None]>0)
    price=-np.sort(-np.where(live,np.take_along_axis(post,index,axis=1),-np.inf),axis=1)
    assert np.array_equal(base.decide(final,p,price,live,seats,np.zeros_like(price)),final)
    m=np.load(FORECAST)
    center=np.where(live,price,0.).sum(1)/live.sum(1).clip(min=1)
    spread=np.sqrt(np.square(np.where(live,price-center[:,None],0.)).sum(1)/live.sum(1).clip(min=1))
    gap=penalty(dates(rows),p,m['bands'][-1],m['widths'][-1])
    return base.decide(final,p,price,live,seats,-m['weights'][-1]*spread[:,None]*gap)


def predict(plan):
    rows,test,catalog,final,items,post,known,cache=plan
    paths=source()
    if CACHE.exists():
        z=np.load(CACHE)
        assert z['source'].tolist()==paths
        np.testing.assert_array_equal(z['qids'],test)
        return z['top']
    tick=time.perf_counter()
    pool,price,live,seats=base.menus(final,items,post,known[items])
    np.testing.assert_array_equal(base.decide(final,pool,price,live,seats,np.zeros_like(price)),final)
    needed=np.unique(pool[live])
    with base.e5.complete.original.FileLock(str(base.e5.complete.original.ROOTX/'runner.lock'),timeout=90):
        long=base.e5.gallery(needed)
        x=buyer_vectors(rows,cache)
    real,pseudo=base.e5.load_heads(x)
    short=np.load(base.c150.file(2))['v']
    raw=base.c150.measure(x.mean(1),short,pool)
    scale=base.c150.TAU*float(np.load(base.RESULT)['coefficient'])
    rates=[scale*(base.c150.measure(head,long,pool)-raw) for head in (real,pseudo)]
    gold=base.decide(final,pool,price,live,seats,rates[0])
    expanded=base.decide(final,pool,price,live,seats,rates[1])
    mean=base.decide(final,pool,price,live,seats,(rates[0]+rates[1])*.5)
    feature,real_post,pseudo_post=router.inputs(price,live,seats,*rates)
    frozen=np.load(router.OUT)['weight']
    with np.errstate(divide='ignore'):
        mixed_score=np.log(router.mixed(feature,real_post,pseudo_post,frozen))
    adapted=base.decide(final,pool,mixed_score,live,seats,np.zeros_like(price))
    confirmed=consensus(final,gold,expanded)
    time_choice=calendar(rows,final,items,post,known,seats)
    changed=(final!=expanded).any(1)
    time_choice=np.where(changed[:,None],expanded,time_choice)
    focus=known[final]
    all_lists=np.stack([expanded,mean,adapted,confirmed,time_choice])
    for lists in all_lists:
        assert np.array_equal(lists[focus],final[focus]) and np.array_equal(known[lists],focus)
        assert (np.diff(np.sort(lists,axis=1),axis=1)>0).all()
    base.c150.save(CACHE,top=all_lists,source=paths,qids=test,seconds=time.perf_counter()-tick)
    return all_lists


def measured():
    a=base.read(base.REPORT)
    b=base.read(guard.REPORT)
    c=base.read(router.REPORT)
    d=base.read(base.F/'calendar_v649.json')
    return {key:{v:m for v,m in rows} for key,rows in (
        ('expanded',[(v,a[v]) for v in base.V]),
        ('mean',[(v,b[v]['mean']) for v in base.V]),
        ('router',[(v,c[v]) for v in base.V]),
        ('agreement',[(v,b[v]['agreement']) for v in base.V]),
        ('calendar',[(v,d[v]['v649_e5_calendar32']) for v in base.V]),
    )}


def export():
    plan=inputs()
    test,catalog,before=plan[1:4]
    result=predict(plan)
    metrics=measured()
    gitref=subprocess.check_output(['git','log','-1','--format=%H','--',Path(__file__).name],text=True).strip()
    for name,slate in zip(KEYS,result):
        version='v649_leaf384_'+name
        csv=Path('submission')/version/'2024320335_final.csv'
        csv.parent.mkdir(parents=True,exist_ok=True)
        temporary=csv.with_suffix('.pending')
        submit(None,temporary,test.tolist(),catalog[slate].tolist())
        check(temporary,DATA)
        np.testing.assert_array_equal(read_anchors(temporary,test,catalog),slate)
        if csv.exists():
            assert base.c150.sha(csv)==base.c150.sha(temporary)
            temporary.unlink()
        else:
            temporary.rename(csv)
        receipt=Path('releases')/version/'submission_check.json'
        receipt.parent.mkdir(parents=True,exist_ok=True)
        detail=dict(submission=csv.as_posix(),sha256=base.c150.sha(csv),rows=len(test),version=version,
                    local_archive_comparison=metrics[name],stage='locked official v649 cached prior, inference only',
                    prior_sha256=base.read(RECEIPT)['sha256']['submission'],
                    post_price_sha256=base.c150.sha(OFFICIAL/'post_649.npz'),
                    lineage='Inherits the preserved v649 cohort-price artifact. No cohort recalculation or new fit.',
                    validation='schema, alignment, uniqueness and catalog membership',
                    changed_queries=int((~(slate[:,:,None]==before[:,None,:]).any(2).all(1)).sum()),
                    kaggle_score=None, uploaded=False,git_commit=gitref)
        if receipt.exists():assert base.read(receipt)==detail
        else:base.record(receipt,detail)
        print('CSV',csv.as_posix(),detail['changed_queries'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(3)
    with base.c150.threadpool_limits(3):
        export()

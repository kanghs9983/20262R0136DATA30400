"""Build requested local comparison CSVs. Never upload, train or promote."""
from pathlib import Path
import json,hashlib,time,subprocess
import numpy as np
from threadpoolctl import threadpool_limits
from main import records,submit
from official_local_index import DIR,DATA,ARCH
from official_joint_panels import source
from check_submission import recorded_submission,check
from v04_rival_fusion import read_anchors
from exchange_benchmark import OUT as EX,ROOT
from transport_policy import weights
from transport_final_policy import run_batch,NAMES
from choice_fusion import merge,design
from outside_pressure import clear
from decoy_reference import calibrate
from verify_clock_release import DEST,select

ORIG=ROOT/'v307_transport_official'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path,ids):
    with np.load(path) as z:
        assert np.array_equal(z['qids'],ids)
        return {k:z[k] for k in z.files if k!='qids'}

def stack(folder,size,ids):
    parts=[load(folder/f'{i:05d}.npz',ids[i:i+size]) for i in range(0,len(ids),size)]
    return {k:np.vstack([z[k] for z in parts]) for k in parts[0]}

def score_market(ids,known,bank):
    file=DEST/'market.npz'
    if not file.exists():
        cat=stack(ORIG/'catalog',256,ids)
        beta=np.load(EX/'weights.npz')['beta']
        w=json.loads((EX/'v312_cavity.json').read_bytes())['details']['calibration']
        pools=[];odds=[]
        for i in range(0,len(ids),384):
            sl=slice(i,i+384)
            f=load(DEST/'evidence'/f'{i:05d}.npz',ids[sl])
            idx=np.argsort(-f['score'],axis=1,kind='stable')
            x=dict(known=known,cat=cat['rank'][sl],cat_score=cat['score'][sl],
                   wide=np.take_along_axis(f['pool'],idx,1),
                   wide_score=np.take_along_axis(f['score'],idx,1),**select(bank,sl))
            p=merge(x)
            pools.append(p)
            odds.append(design(x,p)@beta)
        p=np.vstack(pools);s=np.vstack(odds)
        assert p.shape==(len(ids),300) and np.isfinite(s).all()
        cost,tot=clear(p,s,w)
        assert np.isfinite(cost).all() and np.isfinite(tot).all()
        np.savez(file,qids=ids,p=p,s=s,cost=cost,tot=tot)
    return load(file,ids)

def export(key,base,cfg,ids,catalog,pred,checked,ledger=EX,*,compliance=None):
    old=Path(cfg['submission'])
    path=Path('submission')/key/old.name
    path.parent.mkdir(exist_ok=True,parents=True)
    assert len(ids)==len(np.unique(ids))==19858 and pred.shape==(len(ids),10)
    assert 0<=pred.min()<=pred.max()<len(catalog)
    temp=path.with_suffix('.pending')
    submit(None,temp,ids.tolist(),catalog[pred].tolist())
    check(temp,DATA)
    assert np.array_equal(pred,read_anchors(temp,ids,catalog))
    assert sha(old)==cfg['sha256']['submission']
    if path.exists():
        assert sha(path)==sha(temp)
        temp.unlink()
    else:temp.rename(path)
    receipt=json.loads((ledger/f'{key}.json').read_bytes())
    added=~(pred[:,:,None]==base[:,None,:]).any(2)
    local={}
    for row in receipt['rows']:
        v=row['partition']
        h=checked[v][key]
        assert h==round(row['r10']*4000)
        local[v]=dict(matches=h,recall10=row['r10'],new=row['new_hits'],lost=row['lost_hits'],net=row['delta_hits'])
    report=dict(version=key,anchor_version=cfg['version'],submission=path.as_posix(),
        sha256=dict(submission=sha(path),anchor=sha(old)),queries=len(ids),
        test_changed_queries=int(added.any(1).sum()),test_replaced_items=int(added.sum()),
        local_validation=local,comparison_view='main',catalog_reviews=5,
        reference_slots=[0,1,2],query_slots=[3,4],automatic_gate_met=receipt['meets_threshold'],
        reason='Explicit request to export local comparison files only',
        compliance=compliance or 'E5-small provenance unresolved in legacy stack. No clearance for submission.',
        submitted=False,kaggle_public_recall_at_10=None,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    dst=Path('releases')/key/'submission_check.json'
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():assert json.loads(dst.read_bytes())['sha256']==report['sha256']
    else:dst.write_text(json.dumps(report,indent=2))
    print(key,len(ids),int(added.any(1).sum()),int(added.sum()),'digest',sha(path)[:12],flush=True)

def run():
    start=time.perf_counter()
    checked=json.loads((DEST/'verified.json').read_bytes())
    assert len(list((DEST/'evidence').glob('*.npz')))==52
    c=dict(np.load(ARCH/'case.npz'))
    ids=c['qids']
    mem=np.load(DIR/'memory.npz')
    known=mem['inv']>=0
    assert np.array_equal(mem['qids'],ids) and known.sum()==20000
    assert np.array_equal(known[c['items']],c['known'])
    cfg=recorded_submission('v307_transport')
    old=recorded_submission('v278_checked')
    for obj in (cfg,old):assert sha(Path(obj['submission']))==obj['sha256']['submission']
    cat=np.array([r['item_id'] for r in records(DATA/'catalog.json')])
    assert len(np.unique(cat))==len(cat)==50000
    base=read_anchors(Path(cfg['submission']),ids,cat)
    fixed=read_anchors(Path(old['submission']),ids,cat)
    bank=stack(ORIG/'warm',256,ids)
    assert known[bank['neural']].all() and known[bank['tree']].all()
    market=score_market(ids,known,bank)
    print('market ready',round(time.perf_counter()-start,1),flush=True)
    events=load(DEST/'events.npz',ids)
    h,a=source(ids,'v119')
    r,b=source(ids,'v121')
    assert np.array_equal(h,r)
    z=np.load(ARCH/'model.npz')
    theta=[z[k] for k in ('mu','sd','beta','cov')]
    dense=np.load(DIR/'vectors.npz')['rank']
    span=np.load(DIR/'spans.npy')
    curves=calibrate('main')
    w=weights()
    target=DEST/'decisions'
    target.mkdir(exist_ok=True)
    results={name:[] for name in NAMES}
    for i in range(0,len(ids),384):
        sl=slice(i,i+384)
        dest=target/f'{i:05d}.npz'
        if not dest.exists():
            data=load(ORIG/'pairs'/dest.name,ids[sl])
            shifts=load(DEST/'evidence'/dest.name,ids[sl])
            assert np.array_equal(data['pool'][:,:64],shifts['pool'][:,:64])
            cost=tuple(market[k][sl] for k in ('p','s','cost'))+(market['tot'],)
            pairs=bank['neural'][sl]
            from paired_market import gather
            tree=gather(pairs,bank['tree'][sl],bank['tree_score'][sl])
            ref=(pairs,bank['neural_score'][sl],tree,known)
            y=run_batch(select(c,sl),theta,span[sl],dense[sl],fixed[sl],base[sl],
                (h[sl],a[sl],b[sl]),cost,events['peer'][:,sl],known,data,w,shifts,ref,curves)
            np.savez(dest,qids=ids[sl],**y)
        block=load(dest,ids[sl])
        for k in NAMES:results[k].append(block[k])
        if i//384%10==0:print('decisions',i,round(time.perf_counter()-start,1),flush=True)
    x,y=[np.vstack(results[k]) for k in NAMES]
    print('different sets',int((np.sort(x,1)!=np.sort(y,1)).any(1).sum()),flush=True)
    for k,pred in zip(NAMES,[x,y]):export(k,base,cfg,ids,cat,pred,checked)
    assert sha(Path(cfg['submission']))==cfg['sha256']['submission']
if __name__=='__main__':
    with threadpool_limits(3):run()

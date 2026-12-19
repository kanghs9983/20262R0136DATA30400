"""Ex post bounds on locked local decisions. No exported per-query oracle.
No ranker may consume these aggregates or the identity of any winning arm.
"""
from pathlib import Path
import json,hashlib,sys
import numpy as np

F=Path('outputs/universe_choice/frontier')
ROOT=Path('cache/numeric/universe_choice/frontier')
D=ROOT/'replication/court'
REPORT=F/'attainable_locked.json'
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def archive():
    yield 'frontier',ROOT/'choices_pilot.npz'
    yield 'revelation',ROOT/'disclosed.npz'
    yield 'arbiter',ROOT/'arbiter/choices.npz'
    yield 'censored',ROOT/'two_out/held.npz'
    yield 'court',D/'locked_pilot.npz'
    yield 'coherence',D/'rival_law_pilot.npz'
    for method in ('capture','entry','jury','normalized','objections','packs','proper',
                   'transfer','twins','unified','witness','competition_metric','rotation_market'):
        yield method,D/(method+'_pilot.npz')
    yield 'double_capture',ROOT/'dual_discovery/double_capture_pilot_locked.npz'
    yield 'complete_market',ROOT/'joint_offers/all_products/joint_menu_pilot.npz'
def ballots():
    for name in ('v401_overlap','v649_protected_origin'):
        a=read(Path('releases',name,'submission_check.json'))
        assert sha(Path(a['submission']))==a['sha256']['submission']
    pilot=np.load(D/'locked_pilot.npz')
    q=pilot['q']
    assert len(np.unique(q))==len(q)==1920
    ix=pilot['where']
    full=np.load(D/'recleared.npz')
    seq=full['q']
    assert np.array_equal(seq[ix],np.tile(q,2))
    proof={}
    store={}
    def source(name,path,key='sha',stamp=None):
        digest=sha(path)
        data=read(F/((stamp or name+'_pilot_result')+'.json'))
        assert digest==data[key],name
        proof[name]=digest
        return np.load(path)
    def add(origin,t,a):
        assert a.shape==(3840,10) and (a>=0).all() and (a<50000).all()
        b=np.sort(a,1)
        assert (np.diff(b,axis=1)>0).all()
        digest=hashlib.sha256(b.astype('i').tobytes()).hexdigest()
        # Count a whole repeated system only once per path.
        store.setdefault(t,{}).setdefault(digest,(origin,b))
    paths=('race','link')
    for study,file in archive():
        z=source(study,file,'frozen' if study=='double_capture' else 'sha')
        assert np.array_equal(z['q'],q),study
        for t in paths:
            for tag,a in zip(z['tags'],z[t],strict=True):add(study+'/'+tag,t,a)
    for name,f in [('certified_all','certified_all'),('response_all','fixed_response_all'),
                   ('factorial_all','all_factorial'),('survival','survival'),('recleared','recleared')]:
        z=source(name,D/(f+'.npz'),stamp=name+'_result')
        both=len(z['q'])==len(seq)
        assert np.array_equal(seq,z['q'] if both else np.tile(z['q'],2))
        for t in paths:
            k=t+'_pred' if both else t
            if k not in z.files:
                assert name=='response_all' and t=='link'
                continue
            for tag,a in zip(z['tags'],z[k],strict=True):add(name+'/'+tag,t,a[ix])
    m=source('interventions',ROOT/'joint_offers/all_products/pilot_interventions.npz','frozen','composition_pilot')
    assert np.array_equal(m['q'],q)
    # Only the prospective intervention. The seven oracle interventions are excluded.
    for t in paths:add('interventions/retain',t,m[t][6])
    z=source('trades',ROOT/'joint_offers/opportunity/all_trades0.npz','hash','all_trades_0')
    assert np.array_equal(z['q'],seq[ix])
    for t in paths:
        for j,a in enumerate(z[t+'_sets']):add('trades/'+str(j),t,a)
    return pilot,full,store,proof

def audit(check):
    pilot,full,store,proof=ballots()
    q,ix,seq=pilot['q'],pilot['where'],full['q']
    paths=('race','link')
    # Candidate set and arm universe sealed before checking labels.
    raw=np.load('outputs/v257_local_index/layout.npz')['gold']
    assert not np.intersect1d(raw[q],raw[-4800:]).size
    gold=raw[seq[ix]]
    summary={'inputs':proof,'n':len(q),'eligible':'aggregate upper bound only'}
    for t in paths:
        old=full[t+'_pred'][0,ix]
        base=(old==gold[:,None]).any(1)
        assert np.array_equal(old,pilot[t][-1])
        contributions=list(store[t].values())
        fresh=np.stack([a for _,a in contributions])
        hits=(fresh==gold[None,:,None]).any(2)
        compact=[i for i,(k,_) in enumerate(contributions) if not k.startswith('competition_metric/')]
        stable=hits[compact]
        in_warm=(full[t+'_warm'][ix]==gold[:,None]).any(1)
        in_cold=(full[t+'_cold'][ix]==gold[:,None]).any(1)
        coldpool=((pilot['candidates'][np.arange(3840)%len(q)]==gold[:,None])&pilot['eligible']).any(1)
        summary[t]={}
        for name,sl in zip(('main','alternate'),np.split(np.arange(len(gold)),2)):
            b=base[sl]
            may=hits[:,sl].any(0)
            alt=stable[:,sl].any(0)
            recover=may&~b
            assert (may|~b).all() and (alt|~b).all()
            pool=np.sort(fresh[:,sl].transpose(1,0,2).reshape(len(sl),-1),1)
            size=1+(np.diff(pool,axis=1)!=0).sum(1)
            individual=hits[:,sl].sum(1)
            out=dict(models=len(fresh),base=int(b.sum()),oracle=int(may.sum()),best_single=int(individual.max()),
                     extra=int(recover.sum()),miss=int((~may).sum()),median_size=float(np.median(size)),
                     without_axes=int(alt.sum()),only_raw=int((may&~alt).sum()),
                     single_support=int((recover&(hits[:,sl].sum(0)==1)).sum()),
                     extra_cold=int((recover&coldpool[sl]).sum()),
                     stranded_cold=int((~may&coldpool[sl]).sum()),
                     missed_by_both_ladders=int((~may&~in_warm[sl]&~in_cold[sl]).sum()))
            summary[t][name]=out
            print(t,name,out)
    # Same view and request only. No merging Main with Alternate.
    both={**store['race'],**store['link']}
    merged=np.stack([v for _,v in both.values()])
    count=(merged==gold[None,:,None]).any(2).sum(0)
    summary['both']={}
    for name,sl in zip(('main','alternate'),np.split(np.arange(len(gold)),2)):
        seen=np.sort(merged[:,sl].transpose(1,0,2).reshape(len(sl),-1),1)
        n=int((count[sl]>0).sum())
        d=dict(arms=len(both),oracle=n,absent=len(sl)-n,needed_90=1728-n,
               median_size=float(np.median(1+(np.diff(seen,axis=1)!=0).sum(1))))
        summary['both'][name]=d
        print('both',name,d)
    combined=F/'attainable_together.json'
    if combined.exists():assert read(combined)==summary
    else:
        assert not check
        with combined.open('x') as f:json.dump(summary,f,indent=2)
    summary.pop('both')
    if REPORT.exists():assert read(REPORT)==summary
    else:
        assert not check
        with REPORT.open('x') as f:json.dump(summary,f,indent=2)
if __name__=='__main__':audit('--verify' in sys.argv)

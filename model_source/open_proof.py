"""Check cached predictions independently of training, without loading text."""
import json,hashlib
from pathlib import Path
import numpy as np

R=Path('outputs')
D=R/'window_learning'
ROOT=R/'open_competition'
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())

def check():
    for tag in ['v401_overlap','v649_protected_origin']:
        cfg=read(Path('releases',tag,'submission_check.json'))
        assert digest(cfg['submission'])==cfg['sha256']['submission']
    target=np.load(R/'v257_local_index/layout.npz')['gold']
    src=np.load(R/'oof_race/slate_train.npz')
    q,p,k=[src[key] for key in ('q','p','k')]
    assert np.array_equal(*np.split(q,2)) and len(np.unique(target[q]))==7679
    assert not np.intersect1d(target[q],target[-4800:]).size
    covered=np.zeros(len(target),bool)
    for i in range(4):
        a,b=[np.load(D/f'availability_{name}{i}.npz') for name in ['ce','pair']]
        assert all(np.array_equal(a[key],b[key]) for key in ['q','train','ev'])
        fit=a['q'];ev=a['ev']
        assert not np.intersect1d(target[fit],target[ev]).size
        assert not covered[ev].any()
        covered[ev]=True
        assert np.unique(a['train']).size==len(a['train'])
        for name,z in [('ce',a),('pair',b)]:
            assert z['model']==digest(D/f'availability_{name}{i}.pt')
        r=np.load(ROOT/f'reader{i}.npz')
        assert np.array_equal(r['q'],ev) and r['model']==digest(D/f'sibling_map{i}.pt')
        assert np.array_equal(p[np.isin(q,ev)],r['p'])
    assert np.array_equal(np.flatnonzero(covered),np.unique(q))
    assert np.all(np.diff(np.sort(p,axis=1),axis=1)>0)
    orders=np.load(ROOT/'orders.npz')
    summary=read(ROOT/'results.json')
    assert summary['lock']==digest(ROOT/'orders.npz')
    assert orders['sources'].tolist()==[digest(ROOT/f'reader{i}.npz') for i in range(4)]
    assert np.array_equal(q,orders['q'])
    true=p==target[q,None]
    rankings=orders['order']
    assert rankings.shape==(4,len(q),300)
    initial=np.load(D/'sibling_race.npz')['r'][-1]
    for name,order in zip(orders['tags'],rankings):
        assert np.all(np.diff(np.sort(order,axis=1),axis=1)==1) and order.min()==0 and order.max()==299
        positive=np.take_along_axis(true,order,1)
        r=np.where(positive.any(1),positive.argmax(1)+1,301)
        if name=='sibling_map':assert np.array_equal(r,initial)
        for view,ix in zip(('main','alternate'),np.split(np.arange(len(q)),2)):
            actual=r[ix]<=10;old=initial[ix]<=10
            z=summary[view][name]
            assert z['new']==(actual&~old).sum() and z['lost']==(old&~actual).sum()
            assert z['net']==actual.sum()-old.sum()
            assert z['hits']==actual.sum()
            assert sum(z['recovered_by_incoming_band'][1:])==((initial[ix]>50)&actual).sum()
    assert np.array_equal(rankings[0,:,:50],rankings[-1][rankings[-1]<50].reshape(len(q),50))
    print('release hashes, 4 folds, 8 paired checkpoints, 4 readers, 61432 candidate permutations and hit counts verified')
if __name__=='__main__':check()

"""Predeclared gate on genuinely omitted training products, with fixed arm on transfer."""
import json
import numpy as np
from link_train import D,ARMS,index,train,sha,design,W,save,torch,threadpool_limits
from link_trial import BASE,R,VIEWS,run
from bridge_eval import assess

REPLAY='python link_trial.py && python link_train.py && python link_gate.py'
def assemble(stage):
    g,f,tr,b,h=design()
    prior=np.load(R/f'domain_bridge/slate_{stage}.npz')
    rows=prior['q']
    old=dict(np.load(BASE/'panel.npz'))
    sel=np.flatnonzero(np.isin(old['rows'],rows))
    assert np.array_equal(old['rows'][sel],rows)
    p,k,s=[old[x][sel] for x in ('p','k','s')]
    result=np.full((3,len(rows),W),np.nan,'f')
    elapsed=peak=0.
    for i in (range(4) if stage=='train' else [4]):
        for col,arm in enumerate(ARMS,1):
            z=np.load(D/f'{arm}{i}.npz')
            assert z['checkpoint']==sha(D/f'{arm}{i}.pt')
            assert np.all(np.isin(z['train'],tr[b[tr]!=i]))
            assert not np.isin(g[z['train']],g[z['q']]).any()
            for dst,src in zip(np.split(np.arange(len(rows)),2),np.split(np.arange(len(z['q'])),2)):
                ids=dst[np.searchsorted(rows[dst],z['q'][src])]
                assert np.array_equal(rows[ids],z['q'][src]) and np.isnan(result[col,ids]).all()
                if col==1:result[0,ids]=z['base'][src]
                else:np.testing.assert_array_equal(result[0,ids],z['base'][src])
                result[col,ids]=z['score'][src]
            elapsed+=float(z['seconds']+z['infer'])
            peak=max(peak,float(z['peak']))
    assert np.isfinite(result).all()
    # Establish common order before comparing to the measured upstream lists.
    base=(-result[0]).argsort(1,kind='stable')
    order=lambda t:np.take_along_axis(t[:,:W],base,1)
    assert np.array_equal(order(p),prior['p'][:,:W])
    return (rows,prior['p'],prior['k'],prior['prior']),np.stack([order(x) for x in result]),elapsed,peak

def evaluate(stage,locked=None):
    path=D/f'{stage}.json'
    if path.exists():return json.loads(path.read_bytes())
    items,z,seconds,peak=assemble(stage)
    names=['decoder',*ARMS]
    d,_=assess('link_'+stage,items,z,names,seconds,peak,REPLAY)
    def floor(name):
        return min(d[v][name]['net'] for v in VIEWS)
    def passes(name):
        return floor(name)>0 and d['intervals'][name]['decoder'][0]>0 and all(
            d[v][name]['net_cold_warm_absent'][1]>0 for v in VIEWS)
    if stage=='train':
        eligible=[a for a in ARMS if passes(a)]
        # Prefer the simpler reader when extra context has no measured advantage.
        if 'marks' in eligible and 'joint' in eligible and d['intervals']['joint']['marks'][0]<=0:
            eligible.remove('joint')
        arm=max(eligible,key=floor) if eligible else None
    else:
        assert locked in ARMS
        arm=locked if passes(locked) else None
    d['advance']=arm
    if arm:
        rows,p,k,s=items
        score=z[names.index(arm)]
        idx=(-score).argsort(1,kind='stable')
        order=lambda t:np.take_along_axis(t[:,:W],idx,1)
        file=D/f'slate_{stage}.npz'
        if not file.exists():
            save(file,q=rows,p=np.c_[order(p),p[:,W:]],k=np.c_[order(k),k[:,W:]],
                 prior=order(score),panel=sha(BASE/'panel.npz'),source=arm)
    print(stage,d['intervals'],arm,flush=True)
    path.write_text(json.dumps(d,indent=2),encoding='utf8')
    return d

def both():
    arm=evaluate('train')['advance']
    if arm and not (D/'reserve.json').exists():
        run('reserve')
        train(4,index('train'),index('reserve'))
        evaluate('reserve',arm)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):both()

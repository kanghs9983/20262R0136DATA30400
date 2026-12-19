"""Assemble strong hard negatives in canonical fold order. Labels are evaluated
only AFTER selection; no missing or low-ranking positive is lifted into a slate."""
import time,json
import numpy as np
from bridge_eval import assess,REPLAY
from bridge_fit import W,design,threadpool_limits,BASE,save,sha,D
from bridge_nested import folder,parts,stem

CMD=REPLAY+' && python bridge_nested.py judges && python bridge_nested.py banks && python bridge_mine.py && python bridge_slates.py'
def create():
    g,f,tr,b,h=design()
    x=dict(np.load(BASE/'panel.npz'))
    assert str(json.loads((D/'reserve.json').read_bytes())['promote'])=='softmax'
    for stage in ('train','reserve'):
        path=D/f'slate_{stage}.npz'
        if path.exists():continue
        ix=np.flatnonzero(np.isin(h[x['rows']],range(8) if stage=='train' else [8]))
        q,p,k,base=[x[key][ix] for key in ('rows','p','k','s')]
        scores=np.full((len(q),W),np.nan,'f')
        peak=sec=0
        if stage=='train':
            assert np.array_equal(q,np.tile(tr,2))
            for i in range(4):
                z=np.load(folder(i)/'mined.npz')
                assert sha(folder(i)/'decoder.pt')==z['model']
                assert not np.intersect1d(g[z['train']],g[z['q']]).size
                assert np.array_equal(np.unique(z['q']),tr[b[tr]==i])
                assert np.all(b[z['train']]!=i)
                for j in parts(i):
                    tm=np.load(stem(i,j//2).with_suffix('.npz'))['train']
                    assert not np.isin(b[tm],[i,j//2]).any()
                    for v in ('main','alternate'):
                        zz=np.load(folder(i)/f'{v}{j}.npz')
                        assert not np.isin(g[zz['bank']],g[z['q']]).any()
                for a,c in zip(np.split(np.arange(len(q)),2),np.split(np.arange(len(z['q'])),2)):
                    dest=a[np.searchsorted(q[a],z['q'][c])]
                    assert np.array_equal(q[dest],z['q'][c]) and np.isnan(scores[dest]).all()
                    scores[dest]=z['score'][c]
                peak=max(peak,float(z['peak']))
                sec+=float(z['seconds']+z['infer'])
        else:
            z=np.load(D/'softmax.npz')
            assert np.array_equal(z['ev'],q) and not np.intersect1d(g[z['fit']],g[q]).size
            scores[:]=z['score']
        assert np.isfinite(scores).all()
        idx=np.argsort(-scores,axis=1,kind='stable')
        sel=lambda a:np.take_along_axis(a[:,:W],idx,axis=1)
        if stage=='train':
            d,_=assess('bridge_outer',(q,p,k,base),[base[:,:W],scores],['panel','nested'],sec,peak,CMD)
            (D/'outer.json').write_text(json.dumps(d,indent=2),encoding='utf8')
        save(path,q=q,p=np.c_[sel(p),p[:,W:]],k=np.c_[sel(k),k[:,W:]],prior=sel(scores),
             first=base[:,:W],panel=sha(BASE/'panel.npz'))
if __name__=='__main__':
    with threadpool_limits(2):create()

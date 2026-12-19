"""Infer category size without the target using only the allowed donor split.
Twenty is a labeled sample size, not a limit on test results or catalog membership.
"""
import numpy as np
import time,json
from pathlib import Path
from scipy.stats import hypergeom
from scipy.special import softmax
from sklearn.preprocessing import normalize
from buyer_slate import DIR,D,L,N,design,verified,save,sha,threadpool_limits,vectors,individual
from relation_memory import allowed

SIZES=np.array([20,35,190])
def estimate(count,total):
    # Flat prior over the three count hypotheses. Never index a global count by label.
    ll=hypergeom.logpmf(count[:,None],20000,SIZES[None],total)
    assert np.isfinite(ll.max(1)).all()
    return softmax(ll,1).astype('f')

def donors():
    paths=Path('data/category_taxonomy.txt').read_text(encoding='utf-8-sig').splitlines()
    mapping={v.strip():j for j,v in enumerate(paths)}
    assert len(mapping)==500
    keys=np.load(L/'layout.npz')['qids']
    g=design()[0]
    docs=json.loads(Path('data/catalog.json').read_bytes())
    ok=allowed(())
    lookup={keys[i]:i for i in ok}
    out=np.full(len(g),-1,'i')
    for row in json.loads(Path('data/train_gold.json').read_bytes()):
        i=lookup.get(row['query_id'])
        if i is not None:
            assert docs[g[i]]['item_id']==row['item_id']
            out[i]=mapping[row['category_path'].strip()]
    assert np.array_equal(np.where(out>=0)[0],ok)
    return out

def posterior(x,proto,live):
    z=x@proto.T
    z[:,~live]=-1.e3
    return softmax(24*z,axis=1)

def build(split,g,f,tr,b,labels,d,c):
    dst=DIR/f'{split}_leaf.npz'
    if dst.exists():return
    t=time.perf_counter()
    path=DIR/f'{split}_expanded.npz'
    z=np.load(path);q,p,k=z['q'],z['p'],z['k']
    out=np.zeros((*p.shape,12),'f')
    counts=[];correct=[]
    for i in range(4) if split=='train' else [4]:
        idx=np.flatnonzero(b[q]==i) if i<4 else np.arange(len(q))
        src=allowed((i,)) if i<4 else allowed(())
        assert not np.intersect1d(g[q[idx]],g[src]).size
        assert not np.isin(p[idx][~k[idx]],g[src]).any()
        cat=labels[src]
        count=np.bincount(cat,minlength=500)
        prob=estimate(count,len(src))
        counts.append(count)
        def center(a):
            y=np.zeros((500,a.shape[1]),'f')
            np.add.at(y,cat,a)
            return normalize(y)
        r=center(c[src])
        doc=center(d[g[src]])
        qprob=posterior(c[q[idx]],r,count>0)
        dprob=posterior(d,doc,count>0)
        # Every considered cold product has zero influence on the prototypes.
        # Historical items receive zero category correction by construction.
        dtop=dprob.argmax(1)
        qtop=qprob.argmax(1)
        if i<4:correct.append((qtop==labels[q[idx]]).mean())
        sham=prob[np.random.default_rng(31511).permutation(len(prob))]
        for j in range(0,len(idx),72):
            sl=slice(j,j+72)
            ii=idx[sl]
            prod=p[ii]
            u=qprob[sl]
            v=dprob[prod]
            joint=v*u[:,None,:]
            mass=joint.sum(2)
            a=np.take_along_axis(u,dtop[prod],axis=1)
            y=np.take_along_axis(v,qtop[sl,None,None],axis=2).squeeze(2)
            common=[np.log1p(mass*500),np.log1p(500*a),np.log1p(500*y),
                    (dtop[prod]==qtop[sl,None]).astype('f'),v.max(2),np.broadcast_to(u.max(1)[:,None],prod.shape)]
            # Independent size hypotheses for both endpoints and their intersection.
            for prior in [prob,sham]:
                small=prior[:,0]
                inv=prior@(20./SIZES).astype('f')
                common.extend([np.broadcast_to((u@small)[:,None],prod.shape),
                               v@small,np.log1p(500*(joint@inv))])
            out[ii]=np.stack(common,2)*(~k[ii])[:,:,None]
        del dprob
    assert np.isfinite(out).all() and not out[k].any()
    save(dst,x=out,counts=np.array(counts),source=sha(path),seconds=time.perf_counter()-t)
    print(split,round(time.perf_counter()-t,2),'q accuracy train-only',np.round(correct,4),flush=True)
if __name__=='__main__':
    with threadpool_limits(3):
        verified()
        g,f,tr,b,h=design()
        labels=donors()
        d=vectors('passage',50000)
        d=normalize(d-d.mean(0))
        x=individual()[0]
        c=normalize(normalize((x-x[f[:N]==0].mean((0,1))).reshape(-1,1024)).reshape(N,5,-1).mean(1))
        for split in ['train','reserve']:build(split,g,f,tr,b,labels,d,c)

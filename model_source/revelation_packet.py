"""Observe an extra judgment only where a reader truly scored a product.
Use the same natural menu and cold role in all arms; never paste in gold."""
import time
import numpy as np
from scipy.special import logsumexp
from frontier_market import F,ROOT,INDEX,source,save,sha,design,commit,threadpool_limits
from open_universe import META,dst,NAMES
from graph_full_run import base
from graph_link_eval import dst as other,inputs
from chance_panel import banks

D=F/'paired'
D.mkdir(exist_ok=True)
LOCAL=ROOT/'coupled_offers.npz'
PACK=D/'anonymous.npy'
BACK=D/'crossings.npz'
FOLD=0
PATHS=[FOLD,*NAMES]
def proof(outer=FOLD):
    return [sha(x) for x in (INDEX,META,dst(outer),dst('race'),dst('link'),other(outer))]
def views(outer=FOLD):
    g,_,tr,b,h=design()
    meta=np.load(META)
    pool=np.load(INDEX)
    assert pool['source'].tolist()==source()
    masks,dig=banks()
    assert meta['bank'].tolist()==dig
    cand,allowed,initial=pool['p'],pool['ok'],pool['prior']
    for ai,n in enumerate([outer,*NAMES]):
        assert meta['files'][outer if ai==0 else 3+ai]==sha(dst(n))
        a=np.load(dst(n))
        if not ai:
            q,p,k,s,v=[a[f] for f in ('q','p','k','s','view')]
            assert np.array_equal(np.sort(q),tr[b[tr]!=outer])
            fold=outer
        else:
            rows=b[a['q']]==outer
            q,p,k=[a[f][rows] for f in ('q','p','k')]
            assert np.array_equal(q,np.tile(tr[b[tr]==outer],2))
            fold=4
            v=np.repeat([0,1],len(q)//2)
            if n=='race':s=base(outer,q,p)[1]
            else:
                data=np.load(other(outer))
                assert data['proof'].tolist()==inputs(outer)
                for t,w in zip(('q','p','k'),(q,p,k)):np.testing.assert_array_equal(w,data[t])
                s=data['logits']
        # Only the row's own reference snapshot is ever consulted.
        seq=tr.searchsorted(q)
        r=cand[seq]
        valid=allowed[seq]&~masks[v[:,None],fold,h[q,None],r]
        assert np.array_equal(k,masks[v[:,None],fold,h[q,None],p])
        assert not (valid&np.isin(r,g[np.flatnonzero(design()[1]==0)])).any()
        ii,jj=np.where(valid)
        keys=ii.astype('i8')*50000+r[ii,jj]
        order=np.argsort(keys)
        x,y=np.where(~k)
        wanted=x.astype('i8')*50000+p[x,y]
        found=order[np.searchsorted(keys[order],wanted)]
        assert np.array_equal(wanted,keys[found])
        offered=np.zeros_like(valid)
        offered[x,jj[found]]=True
        assert offered.sum()==len(x)
        e=initial[seq].astype('d')
        anchor=logsumexp(np.where(offered,e,-np.inf),1)
        z=e.copy()
        shift=anchor-logsumexp(np.where(k,-np.inf,s.astype('d')),1)
        z[x,jj[found]]=s[x,y]+shift[x]
        np.testing.assert_allclose(logsumexp(np.where(offered,z,-np.inf),1),anchor,atol=1.e-6)
        assert np.all(z[~offered]==e[~offered])
        pairs=np.stack([e,z],axis=2).astype('f')
        print(str(n),'menu',len(q),int(valid.sum()),int(offered.sum()),flush=True)
        yield seq,valid,offered,pairs

def pack():
    if LOCAL.exists():
        z=np.load(LOCAL)
        assert z['inputs'].tolist()==proof() and z['packet']==sha(PACK)
        return
    tic=time.perf_counter()
    seq,live,seen,bids=map(np.concatenate,zip(*views()))
    rng=np.random.default_rng()
    row=rng.permutation(len(seq))
    col=rng.random(live.shape,dtype='f').argsort(1)
    ordered=np.rint((bids-bids.max((1,2),keepdims=True))*2048).astype('i4')
    assert (ordered[live]>-1000000).all()
    ordered[~live]=-1000000
    anon=np.take_along_axis(ordered,col[:,:,None],1)[row]
    assert not PACK.exists()
    np.save(PACK,anon,allow_pickle=False)
    save(LOCAL,seq=seq,live=live,seen=seen,bids=bids,rows=row.argsort(),cols=col.argsort(1).astype('u2'),
        packet=sha(PACK),inputs=proof(),seconds=time.perf_counter()-tic,commit=commit())
    print('ready',anon.shape,flush=True)

if __name__=='__main__':
    with threadpool_limits(2):pack()

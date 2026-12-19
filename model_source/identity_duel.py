"""Candidate-conditioned lexical witnesses. All joins and identities remain local.

One unit is a review/catalog n-gram. For each retrieved product measure how
often other listings carrying this same unit appear in two comparison sets,
all 47 opponents and the subset that are also close catalog neighbors.
Missing observations count only when locally supported. Keep no token values
or positions. The trainer receives only permuted, quantized measurements.
"""
import hashlib,time
from pathlib import Path
import numpy as np
from scipy.sparse import load_npz
from threadpoolctl import threadpool_limits

ROOT=Path('outputs')
L=ROOT/'v257_local_index'
B=ROOT/'v634_listing'
T=ROOT/'v639_duel'
T.mkdir(exist_ok=True)
W=48
def load():
    q=load_npz(L/'q.npz').astype('i')
    assert q.data.min()>0 and q.data.max()<=5
    def binary(field):
        x=load_npz(L/f'{field}.npz').astype('i')
        x.data.fill(1)
        return x
    names=binary('title')+2*binary('store')+4*binary('body')
    names.sort_indices()
    # A positive intersection encodes both field flags and supporting review
    # count. Integers only, with the flags recovered modulo eight.
    q.data=1+8*(q.data-1)
    z=np.load(L/'layout.npz')
    idf=np.log(50001/(z['df']+.5)).astype('f')
    return q,names,idf,z['meta'],np.load(ROOT/'v564_siblings/contrast.npz')['nbr']

def witnesses(rows,p,source):
    q,d,idf,meta,nbr=source
    n=len(p)
    # No scores or winners used in the opponent graph.
    close=(nbr[p][:,:,:,None]==p[:,None,None,:]).any(2)
    degree=close.sum(2)
    assert not np.diagonal(close,axis1=1,axis2=2).any()
    # Retain exact intersections and deduplicate a term across all 48 items.
    cross=q[np.repeat(rows,W)].multiply(d[p.ravel()]).tocoo()
    bag,slot=divmod(cross.row,W)
    keys=(bag.astype(np.int64)*len(idf)+cross.col)
    u,inv=np.unique(keys,return_inverse=True)
    r,term=divmod(u,len(idf))
    flags=cross.data%8
    assert np.all(flags>0)
    support=np.zeros(len(u),'u1')
    support[inv]=1+(cross.data//flags-1)//8
    assert np.all((1<=support)&(support<=5))
    field=np.zeros((len(u),W),'u1')
    field[inv,slot]=flags
    # Ragged associations, accumulated in the direction of the candidate.
    near=np.zeros_like(field)
    loc,j=np.where(field>0)
    for i in range(0,len(loc),8192):
        a,b=loc[i:i+8192],j[i:i+8192]
        np.add.at(near,a,close[r[a],:,b].astype('u1'))
    # Shared vocabulary elsewhere carries less product-specific information.
    term_count=(field!=0).sum(1)
    out=np.zeros((n,W,8,10),'u1')
    for positive,limit,offset in [(True,5,0),(False,3,5)]:
        i,j=np.where(field>0 if positive else ((near>0)&(field==0)))
        v=term[i]
        a=r[i]
        g=field[i,j]
        c=near[i,j]
        all_other=term_count[i]-int(positive)
        local=(c+.5)/(degree[a,j]+1.)
        weight=idf[v]*np.sqrt(support[i])*(1+.25*meta[v,1])
        # Local odds, not the hidden product label, determine eligibility.
        # The local classifier can learn to ignore missing words entirely.
        weight*=np.where(positive,1.,local)
        group=a*W+j
        order=np.lexsort((-weight,group))
        gs=group[order]
        pos=np.arange(len(gs))-np.maximum.accumulate(np.where(np.r_[True,gs[1:]!=gs[:-1]],np.arange(len(gs)),0))
        use=pos<limit
        ix=order[use]
        stats=np.column_stack([idf[v]/11,support[i]/5,meta[v,0],meta[v,1],
            (g&1)>0,(g&2)>0,(g&4)>0,all_other/47,local,degree[a,j]/16])
        out[a[ix],j[ix],pos[use]+offset]=np.rint(255*np.clip(stats[ix],0,1)).astype('u1')
    return out,close

def make(j,source):
    dest=T/f'local{j}.npz'
    if not dest.exists():
        t=time.perf_counter()
        data=np.load(B/f'bag{j}.npz')
        p,r=data['p'],data['rows']
        assert p.shape==(len(r),W) and (np.diff(np.sort(p,1),axis=1)>0).all()
        pieces=[witnesses(r[i:i+64],p[i:i+64],source) for i in range(0,len(p),64)]
        words,edges=[np.concatenate(xs) for xs in zip(*pieces)]
        np.savez(dest,words=words,edges=edges,p=p,rows=r,seconds=time.perf_counter()-t)
        print('local block',j,len(r),round(time.perf_counter()-t,1),flush=True)
    z=np.load(dest)
    if j>=4:return
    path=T/f'anonymous{j}.npz'
    if not path.exists():
        data=np.load(B/f'bag{j}.npz')
        rng=np.random.default_rng(304639+j)
        n=len(z['rows'])
        rows=rng.permutation(n)[:,None]
        order=np.argsort(rng.random((n,W)),axis=1)
        target=(order==data['target'][rows]).argmax(1)
        r=z['rows'][rows.ravel()]
        assert np.all(r<15199)
        assert np.array_equal(z['p'][rows,order][np.arange(n),target],np.load(L/'layout.npz')['gold'][r])
        e=z['edges'][rows[:,:,None],order[:,:,None],order[:,None,:]]
        np.savez_compressed(path,measure=z['words'][rows,order],base=data['coarse'][rows,order],
                  adjacent=np.packbits(e,axis=2),choice=target.astype('u1'))
    pack=np.load(path,allow_pickle=False)
    assert set(pack.files)=={'measure','base','adjacent','choice'}
    n=len(z['rows'])
    for k,shape in zip(('measure','base','adjacent','choice'),[(n,48,8,10),(n,48,5),(n,48,6),(n,)]):
        assert pack[k].shape==shape and pack[k].dtype==('i1' if k=='base' else 'u1')
    print('numeric packet',j,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    with threadpool_limits(2):
        a=load() if not all((T/f'local{j}.npz').exists() for j in range(5)) else None
        for j in range(5):make(j,a)

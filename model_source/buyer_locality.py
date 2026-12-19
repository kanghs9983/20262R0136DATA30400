"""Where in a listing do DIFFERENT customers' non-shared cues co-occur?
Shuffle only inside each field, preserving term frequencies and all customer masks.
No cross-customer evidence from any other listing is needed for inference.
"""
import sys,time
from pathlib import Path
import numpy as np
from held_menus import get,OUT as MENU,D,sha,save,commit,threadpool_limits
from scope_data import unpack,D as WINDOW,verified
from scope_trial import matrix
OUT=D/'buyer_locality.npz'
KEYS=('title','store','features','description')
BLOCK=24

def source():return [sha(Path(__file__)),sha(MENU),*[sha(WINDOW/(k+'.npz')) for k in (*KEYS,'review')]]

def tables():
    fields=[unpack(k) for k in KEYS]
    counts=sum(matrix(*x) for x in fields)
    idf=(np.log(50001/(counts.getnnz(0)+.5))-2.).clip(0,6).astype('f')
    v,w=unpack('review')
    by=matrix(v,w)
    mask=sum((1<<j)*by[j::5] for j in range(5)).astype('i')
    return fields,idf,mask

def prepare(f):
    start,w=f
    n=np.diff(start)
    row=np.repeat(np.arange(len(n)),n)
    pos=np.arange(len(w))-start[row]
    # Single immutable permutation per catalog item, independent of requests.
    rng=np.random.default_rng(691211)
    alt=np.empty(len(w),'i')
    for a,b in zip(start,start[1:]):
        alt[a:b]=rng.permutation(int(b-a))
    return start,w,pos//BLOCK,alt//BLOCK

def compact(pick,field,by,idf):
    start,w,pos,alt=field
    n=np.diff(start)[pick]
    r=np.repeat(np.arange(len(n)),n)
    at=start[pick][r]+np.arange(len(r))-(np.cumsum(n)-n)[r]
    ws=w[at]
    codes=by[r,ws]
    v=idf[ws]
    use=(codes!=0)&(v>0)
    rr=r[use]
    codes=codes[use]
    v=v[use]
    same=(codes&(codes-1))!=0
    spans=((n+BLOCK-1)//BLOCK)
    origin=spans.cumsum()-spans
    owner=np.repeat(np.arange(len(n)),spans)
    def summary(group,mask):
        return np.bincount(group,weights=mask,minlength=len(n))
    common=summary(rr,same*v)
    t=~same
    word=np.log2(codes[t]).astype('i')
    def evidence(index):
        vals=np.bincount(index*5+word,weights=v[t],minlength=len(owner)*5).reshape(-1,5)
        # Only terms supported by one buyer enter. Each pair consists of
        # distinct terms owned by different buyers.
        wt=vals.sum(1)
        pair=((wt**2-(vals**2).sum(1))*.5).clip(0.)
        best=np.zeros(len(n))
        np.maximum.at(best,owner,pair)
        active=(vals>0).sum(1)
        return np.column_stack((summary(owner,pair),best,summary(owner,active>=2),summary(owner,active>=3)))
    named=rr[t]
    words=np.bincount(named*5+word,weights=v[t],minlength=len(n)*5).reshape(-1,5)
    total=words.sum(1)
    full=((total**2-(words**2).sum(1))*.5).clip(0.)
    counts=np.column_stack([n,common,total,full,(words>0).sum(1)])
    one,two=[evidence(origin[named]+group[at[use][t]]) for group in [alt,pos]]
    assert (one[:,0]<=full+.00001).all() and (two[:,0]<=full+.00001).all()
    assert np.allclose(one[n<=BLOCK],two[n<=BLOCK])
    return np.log1p(np.column_stack([counts,one,two])).astype('f')

def build(check):
    timer=time.perf_counter()
    verified()
    a=get()
    q=a['q']
    codes,inds=np.unique((a['items']+np.arange(len(q))[None,:,None]*50000).ravel(),return_inverse=True)
    who,pick=divmod(codes,50000)
    fields,idf,masks=tables()
    packed=[]
    for k,f in enumerate(fields):
        atoms=prepare(f)
        out=[]
        for lo in range(0,len(q),64):
            s=slice(*np.searchsorted(who,[lo,lo+64]))
            mat=masks[q[lo:lo+64]].toarray().astype(np.int8)
            class Match:
                def __getitem__(self,idx):return mat[who[s][idx[0]]-lo,idx[1]]
            out.append(compact(pick[s],atoms,Match(),idf))
        a1=np.vstack(out)
        assert a1.shape==(len(codes),13) and np.isfinite(a1).all()
        packed.append(a1)
        print('locked field',k,'nonzero',int((a1[:,9]>0).sum()),flush=True)
    data=dict(row=inds.reshape(a['items'].shape).astype('i'),x=np.stack(packed,1),signature=source())
    if OUT.exists():
        z=np.load(OUT)
        for k,v in data.items():np.testing.assert_array_equal(v,z[k])
    else:
        assert not check
        save(OUT,**data,seconds=time.perf_counter()-timer,commit=commit())
    print('frozen',len(codes),flush=True)

if __name__=='__main__':
    with threadpool_limits(2):build('--verify' in sys.argv)

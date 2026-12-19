"""Construct wordpiece windows for a permutation-equivariant five-way reader.
Input curation uses no candidate labels or reference memory.
"""
import time
import numpy as np
from pinned_bert import OUT as PRETRAIN
from alignment_inputs import OUT as MINED
from local_postings import OUT as L,N
OUT=L.parent/'v447_sets'
OUT.mkdir(exist_ok=True)
Q=96
K=5
D=40
def windows():
    path=OUT/'windows.npz'
    if path.exists():return
    start=time.perf_counter()
    z=np.load(PRETRAIN/'pieces.npz')
    q=z['review'].reshape(-1,5,96)
    # Favor content covered by independent reviews without ignoring rare mentions.
    cuts=[]
    for j in range(0,len(q),256):
        a=q[j:j+256]
        n=len(a)
        count=np.zeros((n,30522),np.uint8)
        u=np.arange(n)[:,None]
        for b in range(5):count[u,a[:,b]]+=1
        f=count[u[:,:,None],a]
        mass=np.minimum(z['idf'][a],7.)*(1+.45*(f>=2)+.3*(f>=3))
        cum=np.concatenate([np.zeros((n,5,1)),mass.cumsum(2)],2)
        # Never choose the original [CLS]. A segment separator is inserted once.
        loc=(cum[:,:,19:]-cum[:,:,1:-18]).argmax(2)+1
        x=np.take_along_axis(a,loc[:,:,None]+np.arange(18),axis=2)
        out=np.zeros((n,5,19),'i')
        out[:,:,:18]=np.where(x==102,0,x)
        np.put_along_axis(out,(out!=0).sum(2,keepdims=True),102,axis=2)
        cuts.append(np.column_stack([np.full(n,101,'i'),out.reshape(n,-1)]))
    query=np.vstack(cuts)
    doc=z['title'][:,:D].copy()
    doc[doc[:,-1]!=0,-1]=102
    assert query.shape==(len(q),Q) and np.all((query==102).sum(1)>=5)
    assert (doc[:,0]==101).all() and np.all((doc==102).any(1))
    # Prevent each product slot from attending to any other product slot.
    # The review section sees the entire set. All item segments reuse positions.
    owner=np.repeat(np.arange(K+1),[Q]+[D]*K)
    mask=(owner[:,None]==0)|(owner[None,:]==0)|(owner[:,None]==owner[None,:])
    pos=np.r_[np.arange(Q),np.tile(np.arange(Q,Q+D),K)]
    typ=(owner!=0).astype('i')
    np.savez(path,q=query,d=doc,pos=pos,typ=typ,mask=mask,seconds=time.perf_counter()-start)
    print('packed',query.shape,doc.shape,len(pos),flush=True)
def examples(epoch):
    z=np.load(MINED/'train.npz')
    p,s=z['p'],z['s']
    y=np.load(L/'layout.npz')['gold'][:N]
    assert len(p)==N and np.array_equal((p==y[:,None]).any(1),z['ok'])
    rng=np.random.default_rng(304447+epoch)
    take=rng.permutation(np.flatnonzero(z['ok']))
    rivals=s[take].copy()
    rivals[p[take]==y[take,None]]=-np.inf
    # Two close rivals and two covering a broader band of uncertainty.
    force=rivals+rng.gumbel(size=rivals.shape)*(1.15 if epoch==0 else .6)
    best=np.argpartition(-force,1,axis=1)[:,:2]
    np.put_along_axis(rivals,best,-np.inf,axis=1)
    wide=np.argpartition(-(rivals+rng.gumbel(size=rivals.shape)*2),1,axis=1)[:,:2]
    choices=np.column_stack([z['r'][take],best,wide])
    choices=np.take_along_axis(choices,rng.random(choices.shape).argsort(1),1)
    items=np.take_along_axis(p[take],choices,1)
    assert np.all(np.diff(np.sort(items,1),axis=1)>0)
    correct=items==y[take,None]
    assert (correct.sum(1)==1).all()
    return take,items,correct.argmax(1)
def balanced():
    # Three resolvable partitions. Any two blocks from different rounds
    # intersect in one item. All 25 nominees are scored exactly three times.
    x=np.arange(25)//5;y=np.arange(25)%5
    out=np.array([[np.flatnonzero(row==v) for v in range(K)] for row in [y,(x+y)%5,(2*x+y)%5]])
    for i in range(len(out)):
        assert np.array_equal(np.sort(out[i].ravel()),np.arange(25))
        for j in range(i):
            assert np.all((out[i,:,None,:,None]==out[j,None,:,None,:]).sum((2,3))==1)
    return out
if __name__=='__main__':
    windows();balanced()
    print('training groups',len(examples(0)[0]),flush=True)

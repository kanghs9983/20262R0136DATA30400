"""For each candidate, which subsets of its eight strongest lexical
observations are jointly explained by every other candidate in that query?
The receiving document may use its full set of postings. Local index offsets
are never features, and labels and readers are not involved in the index."""
import time
import numpy as np
from duel_relay_words import EDGES,inputs,design,sha,save,commit,threadpool_limits,R

D=R/'support_structure'
D.mkdir(exist_ok=True)
LINK=D/'incidence.npz'
def build():
    if LINK.exists():
        assert np.load(LINK)['source']==sha(EDGES)
        return
    start=time.perf_counter()
    a=np.load(EDGES)
    assert a['inputs'].tolist()==inputs()
    keys,ptr,ids,term=(a[k] for k in ['keys','ptr','ids','term'])
    assert np.all(np.diff(keys)>0)
    q,counts=np.unique(keys//50000,return_counts=True)
    assert np.array_equal(q,design()[2])
    pos=np.r_[0,np.cumsum(counts)]
    offset=np.r_[0,np.cumsum(counts**2)]
    allpairs=np.empty(offset[-1],dtype='u1')
    print('incidences',len(allpairs),'max width',counts.max(),flush=True)
    for j,n in enumerate(counts):
        l,h=pos[j:j+2]
        postings=ids[ptr[l]:ptr[h]]
        tokens,loc=np.unique(postings,return_inverse=True)
        table=np.zeros((n,len(tokens)+1),'u1')
        table[np.repeat(np.arange(n),np.diff(ptr[l:h+1])),loc]=1
        top=term[l:h]
        index=np.where(top>0,np.searchsorted(tokens,top),len(tokens))
        # (recipient, claimant, eight words) -> (claimant, recipient)
        z=np.packbits(table[:,index],axis=2,bitorder='little')[:,:,0].T
        assert np.array_equal(np.diag(z),np.packbits(top>0,axis=1,bitorder='little').ravel())
        if j%197==0:
            for source in [0,n-1]:
                row=np.isin(top,ids[ptr[l+source]:ptr[l+source+1]])
                assert np.array_equal(np.packbits(row,axis=1,bitorder='little').ravel(),z[:,source])
        allpairs[offset[j]:offset[j+1]]=z.ravel()
    save(LINK,q=q,keys=keys,pos=pos,offset=offset,mask=allpairs,source=sha(EDGES),
         seconds=time.perf_counter()-start,commit=commit())
    print('prepared',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    with threadpool_limits(2):build()

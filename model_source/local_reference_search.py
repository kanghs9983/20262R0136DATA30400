"""Retrieve the disjoint-slot reference bank directly, applying timeline evidence before pruning."""
from pathlib import Path
import time
import numpy as np
from sklearn.preprocessing import normalize
from local_history import SLOTS,N,H,inputs,reference
from local_witness import bank,aggregate,amounts,pair

DEST=Path('outputs/v268_reference')
K=64

def retrieve(x,y,q,r,qt,rt):
    # Sum of soft alignments to the nearest observed reference date, before top-k selection.
    # Log time scales avoid imposing a universal time window on every product.
    doc=normalize(y[r]).T.tocsr()
    queries=normalize(x[q])
    width=np.ptp(rt,axis=1)
    scale=90.+width*.5
    ranks=[]
    sim=[]
    aligned=[]
    for i in range(0,len(q),96):
        sl=slice(i,i+96)
        raw=(queries[sl]@doc).toarray()
        dates=qt[sl]
        cost=np.zeros_like(raw)
        for j in range(2):
            delta=np.abs(dates[:,j,None]-rt[None,:,0])
            for k in [1,2]:
                np.minimum(delta,np.abs(dates[:,j,None]-rt[None,:,k]),out=delta)
            cost+=np.log1p(delta/scale)
        # Retain non-overlapping candidates if the shared calendar signal is strong.
        adjusted=raw-.015*cost-.004*np.log1p(width/180.)
        b=np.argpartition(-adjusted,K-1,axis=1)[:,:K]
        v=np.take_along_axis(adjusted,b,axis=1)
        pos=np.take_along_axis(b,np.lexsort((b,-v),axis=1),axis=1)
        ranks.append(r[pos])
        sim.append(np.take_along_axis(raw,pos,axis=1))
        aligned.append(np.take_along_axis(adjusted,pos,axis=1))
    return np.vstack(ranks),np.vstack(sim),np.vstack(aligned)

def attributes(x,y,iq,ir,idf,xx,yy,m,left,right,raw,adjusted):
    blocks=[]
    for a in range(0,len(iq),4096):
        i,j=iq[a:a+4096],ir[a:a+4096]
        lexical=pair(x,y,i,j,idf,xx,yy)
        one=m[i][:,left];two=m[j][:,right]
        dt=np.abs(one[:,:,None,0]-two[:,None,:,0])
        ft=[dt.min((1,2)),dt.max((1,2)),np.log1p(dt).mean((1,2)),
            np.log1p(dt.min(2)).mean(1),np.log1p(dt.min(1)).mean(1)]
        for h in range(4):
            u,v=one[:,:,h],two[:,:,h]
            delta=np.abs(u[:,:,None]-v[:,None,:])
            ft.extend([u.mean(1),v.mean(1),u.std(1),v.std(1),np.abs(u.mean(1)-v.mean(1)),
                       delta.min((1,2)),delta.mean((1,2))])
        blocks.append(np.column_stack((lexical,*ft)))
    features=np.vstack(blocks).astype('f')
    features=np.column_stack((features,raw.ravel(),adjusted.ravel()))
    return features

def run():
    DEST.mkdir(exist_ok=True)
    start=time.perf_counter()
    g,m,digest=inputs()
    b=bank()
    df=b[:N*5].getnnz(axis=0)
    idf=np.log((N*5+1)/(df+.5)).astype('f')
    for view,(left,right) in SLOTS.items():
        assert not set(left)&set(right)
        x,y=[aggregate(b,slots,df>.06*N*5) for slots in [left,right]]
        xx,yy=amounts(x,idf),amounts(y,idf)
        def weighted(a):
            f=a.copy()
            f.data=np.sqrt(f.data)*np.sqrt(idf[f.indices])
            return f
        wx,wy=weighted(x),weighted(y)
        for training in (True,False):
            mode='fit' if training else 'eval'
            path=DEST/f'{view}_{mode}.npz'
            if path.exists():continue
            # Each training query is scored once. All fit items serve as references in both views.
            if training:
                q=np.arange(N)[int(view=='alternate')::2]
                r=np.arange(N)
            else:
                q,inv=reference(view,g,False)
                r=inv[inv>=0]
            qt=m[q][:,left,0]
            rt=m[r][:,right,0]
            t=time.perf_counter()
            ranked,raw,adjusted=retrieve(wx,wy,q,r,qt,rt)
            seconds=time.perf_counter()-t
            iq=np.repeat(q,K);ir=ranked.ravel()
            assert not training or (iq.max()<N and ir.max()<N)
            assert np.all(np.diff(np.sort(ranked,1),axis=1)>0)
            valid=~(digest[iq][:,left,None]==digest[ir][:,None,right]).any((1,2))
            features=attributes(x,y,iq,ir,idf,xx,yy,m,left,right,raw,adjusted)
            np.savez(path,valid=valid.reshape(ranked.shape),x=features.reshape(len(q),K,-1),
                     pool=g[ranked],query=q,retrieval=seconds,seconds=time.perf_counter()-t)
            print(view,mode,len(q),len(r),'excluded',int((~valid).sum()),round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    run()

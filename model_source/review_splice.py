"""Local privacy boundary for the masked review-origin experiment.
No lookup tables, hashes, dates, token features, text, embeddings or product
labels leave the machine. The export contains only quantized pair comparisons,
a binary corruption flag and an anonymous four-way omission group.
"""
from itertools import combinations
from pathlib import Path
import time,hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import normalize
from local_postings import matrix
from reference_verifier import source,hard,save
from v522_benchmark import ROOT,N,DEV,LOCAL,VIEWS
from local_history import SLOTS
from unindexed_test import blocks

T=ROOT/'v632_splice'
T.mkdir(exist_ok=True)
I,J=np.array(list(combinations(range(5),2))).T

class Evidence:
    def __init__(self):
        self.g,self.m,self.h,r,self.d,self.group=source()
        # Fixed frozen v1 vectors, row-wise centering only. No learned transforms.
        self.r=normalize(r.reshape(-1,r.shape[-1])).astype('f')
        a=matrix('rev').astype('f')
        self.length=np.log1p(np.diff(a.indptr)).astype('f')
        z=np.load(LOCAL/'layout.npz')
        a.data=np.log1p(a.data)*np.clip(np.log(50001/(z['df'][a.indices]+.5)),0,12)
        self.a=normalize(a).tocsr()
        self.a.sort_indices()
        assert len(self.r)==len(self.length)==len(self.g)*5

    def graph(self,rows,ref,view):
        left,right=SLOTS[view]
        assert not set(left)&set(right)
        idx=np.column_stack((5*rows[:,None]+left,5*ref[:,None]+right))
        h=self.h.ravel()[idx]
        ok=~(h[:,:2,None]==h[:,None,2:]).any((1,2))
        a,b=idx[:,I].ravel(),idx[:,J].ravel()
        tm,stars,v,buy=self.m.reshape(-1,4).T
        dt=np.abs(tm[a]-tm[b])
        s=np.einsum('ij,ij->i',self.r[a],self.r[b])
        w=self.a[a].multiply(self.a[b]).tocsr()
        lex=w.sum(1).A1
        width=np.diff(w.indptr)
        hit=width>0
        mx=np.zeros(len(a),'f')
        if hit.any():mx[hit]=np.maximum.reduceat(w.data,w.indptr[:-1][hit])
        values=[s,lex,mx,np.log1p(width)/5,np.log1p(dt)/10,np.exp(-dt/30),np.exp(-dt/365)]
        for value,scale in [(stars,5.),(buy,1.),(v,6.),(self.length,7.)]:
            values.extend([np.abs(value[a]-value[b])/scale,(value[a]+value[b])/(2*scale)])
        # Coarse relation grid. The comparison graph has no absolute timestamps.
        x=np.stack(values,1).reshape(len(rows),10,-1)
        assert np.isfinite(x).all()
        return np.rint(np.clip(x,0,1)*255).astype('uint8'),ok

    def fit_block(self,j):
        f=T/f'local{j}.npz'
        if f.exists():return np.load(f)
        start=time.perf_counter()
        bank=np.flatnonzero(self.group[self.g[:N]]==j)
        neg=bank[hard(self.d[self.g[bank]])[:,[0,1,2,3,4,6]]]
        assert not (bank[:,None]==neg).any()
        q=np.repeat(bank,7)
        r=np.column_stack([bank,neg]).ravel()
        assert max(q.max(),r.max())<N and (self.group[self.g[r]]==j).all()
        # Neighbor sampling and slot choice are independent of review marks.
        side=np.random.default_rng(304632+j).integers(2,size=len(q))
        out=[];labels=[]
        for v,view in enumerate(VIEWS):
            which=np.flatnonzero(side==v)
            for i in range(0,len(which),512):
                w=which[i:i+512]
                x,ok=self.graph(q[w],r[w],view)
                out.append(x[ok]);labels.append((q[w]!=r[w])[ok])
        save(f,x=np.vstack(out),y=np.concatenate(labels).astype('uint8'),bank=bank,seconds=time.perf_counter()-start)
        print('local training block',j,len(bank),sum(map(len,out)),flush=True)
        return np.load(f)

    def targets(self,dev):
        p,k=blocks(dev)
        idx=np.full(50000,-1,'i')
        idx[self.g]=np.arange(len(self.g))
        first=N if dev else N+DEV
        for off,view in enumerate(VIEWS):
            path=T/(('dev_' if dev else 'held_')+view+'.npz')
            if path.exists():continue
            start=time.perf_counter()
            b=np.split(p,2)[off];ok=np.split(k,2)[off]
            row,col=np.where(ok&(idx[b]>=0))
            rr=idx[b[row,col]]
            assert (rr<first+len(b)).all()
            marks=[];valid=[]
            for i in range(0,len(rr),512):
                s=slice(i,i+512)
                x,keep=self.graph(row[s]+first,rr[s],view)
                marks.append(x[keep]);valid.append(keep)
            use=np.concatenate(valid)
            save(path,x=np.vstack(marks),row=row[use],col=col[use],group=self.group[b[row[use],col[use]]],
                 p=b,seconds=time.perf_counter()-start)
            print('local graph',view,len(b),int(use.sum()),flush=True)

def prepare():
    f=T/'relations.npz'
    z=Evidence()
    if not f.exists():
        groups=[z.fit_block(j) for j in range(4)]
        assert np.array_equal(np.sort(np.concatenate([a['bank'] for a in groups])),np.arange(N))
        x=np.vstack([a['x'] for a in groups]);y=np.concatenate([a['y'] for a in groups])
        folds=np.repeat(np.arange(4,dtype='uint8'),[len(a['y']) for a in groups])
        order=np.random.default_rng(632).permutation(len(x))
        np.savez_compressed(f,edges=x[order],different=y[order],block=folds[order])
    pack=np.load(f,allow_pickle=False)
    assert set(pack.files)=={'edges','different','block'} and all(pack[t].dtype==np.uint8 for t in pack)
    assert pack['edges'].shape==(len(pack['different']),10,15)
    assert np.array_equal(np.unique(pack['different']),[0,1]) and np.array_equal(np.unique(pack['block']),np.arange(4))
    print('allowlisted training bytes',f.stat().st_size,'sha256',hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
    z.targets(True)

if __name__=='__main__':
    with threadpool_limits(3):prepare()

"""Training OOF diagnostics only. No use of old stress or historical labels."""
import json
import numpy as np
from scope_data import D,R,OUT,N,unpack,design,save
from scipy.sparse import csr_matrix

def hits(rows,cols,ids):
    assert rows.shape==cols.shape
    return rows.multiply(cols).dot(ids)

def matrix(ptr,w):
    a=csr_matrix((np.ones(len(w),np.float32),w.astype('i'),ptr),shape=(len(ptr)-1,30522))
    a.sum_duplicates();a.data.fill(1.)
    a.sort_indices()
    return a

def subtract(a,b):
    x=a-a.multiply(b)
    x.eliminate_zeros()
    return x.tocsr()

def analyze():
    out=D/'scope.json'
    if out.exists():return
    g,f,tr,b,h=design()
    z=np.load(R/'oof_race/slate_train.npz')
    rows,p,k,s=[z[n] for n in ('q','p','k','prior')]
    assert np.array_equal(rows,np.tile(tr,2))
    p=p[:,:50];k=k[:,:50];s=s[:,:50]
    correct=p==g[rows,None]
    y=correct.argmax(1)
    n=np.arange(len(p))
    warm=k[n,y]
    d=np.where(~correct&(k==warm[:,None]),abs(s-s[n,y,None]),np.inf)
    other=d.argmin(1)
    mask=(y>=5)&correct.any(1)&(d.min(1)<.2)
    q=rows[mask]
    gold=g[q]
    rival=p[n[mask],other[mask]]
    assert not np.isin(q,np.where(f>=3)[0]).any()
    review,words=unpack('review')
    query=matrix(review[::5],words)
    doc=sum(matrix(*unpack(k)) for k in ('title','store','features','description')).tocsr()
    doc.data.fill(1)
    def head(rows):
        a=rows>103
        return matrix(np.r_[0,a.sum(1).cumsum()],rows[a])
    dh=head(np.load(OUT/'inputs.npz')['passage'][:,3:])
    rh=head(np.load(R/'domain_bridge/tokens.npz')['x'][:,3:].reshape(N,-1))
    rt,dt=subtract(query,rh),subtract(doc,dh)
    idf=np.log(50001/(doc.getnnz(axis=0)+1)).astype('f')
    idf=idf.clip(0)**2
    groups={'prefix':(rh,dh),'late_review':(rt,dh),'late_catalog':(rh,dt),'both_late':(rt,dt)}
    data={}
    for name,(a,b) in groups.items():
        def coverage(ids):
            matched=hits(a[q],b[ids],idf)
            return matched/np.sqrt((b[ids]@idf+1)*(a[q]@idf+1))
        gap=coverage(gold)-coverage(rival)
        data[name]={}
        for ref,active in [('cold',~warm[mask]),('warm',warm[mask])]:
            keep=active&(gap!=0)
            win=gap[keep]>0
            data[name][ref]=[int(keep.sum()),int(win.sum()),float(win.mean()) if len(win) else None]
        print(name,data[name])
    missing=(y>=10)&correct.any(1)
    has_late=rt.getnnz(axis=1)[rows]>0
    rich=(dt.getnnz(axis=1)[g[rows]]>0)
    data['within_11_50']=[int(missing.sum()),int((missing&has_late).sum()),int((missing&rich).sum())]
    data['truncated_catalog']=float((dt.getnnz(axis=1)>0).mean())
    data['within_product_pairs']=len(q)
    data['unique_products']=len(np.unique(q))
    print('within 11:50',data['within_11_50'],data['truncated_catalog'])
    out.write_text(json.dumps(data,indent=2),encoding='utf8')
if __name__=='__main__':analyze()

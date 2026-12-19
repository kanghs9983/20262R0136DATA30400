"""Separate input truncation from token selection and order. Diagnostic only."""
from scope_data import D,R,N,OUT,design,save,REV
from pathlib import Path
import numpy as np,json

def cache(name,n,w):
    v=np.zeros((n,w),'i')
    seen=np.zeros(n,bool)
    for a in (R/'domain_bridge/context').glob(name+'[0-9]*.npz'):
        z=np.load(a)
        assert z['revision']==REV and not seen[z['ix']].any()
        seen[z['ix']]=True
        v[z['ix']]=z['ids']
    assert seen.all()
    return v

def sample():
    g,f,tr,b,h=design()
    z=np.load(R/'oof_race/slate_train.npz')
    q,p,s,k=[z[i] for i in ('q','p','prior','k')]
    assert np.array_equal(q,np.tile(tr,2))
    p,s,k=[a[:,:50] for a in (p,s,k)]
    hit=p==g[q,None]
    y=hit.argmax(1)
    ix=np.arange(len(y))
    ref=k[ix,y]
    d=np.where((k==ref[:,None])&~hit,np.abs(s-s[ix,y,None]),np.inf)
    j=d.argmin(1)
    ok=hit.any(1)&(y>=5)&(d.min(1)<.2)
    return q[ok],np.stack([g[q],p[ix,j]],1)[ok],ref[ok],y[ok],(s[ix,y]-s[ix,j])[ok]

def run():
    dest=D/'matched.json'
    if dest.exists():return
    q,doc,warm,rank,gap=sample()
    head=np.load(R/'domain_bridge/tokens.npz')['x'][:,3:].reshape(N,5,-1)[q]
    chosen=cache('q',N*5,20).reshape(N,5,20)[q]
    listing=np.load(OUT/'inputs.npz')['passage'][doc,3:]
    picked=cache('d',50000,32)[doc]
    idf=np.load(R/'domain_bridge/context/idf.npz')['w']
    out={}
    def add(label,vals):
        d=np.diff(np.asarray(vals)[:,::-1],axis=1).ravel()
        z=[]
        for group in (~warm,warm):
            use=group&(d!=0)
            # Resample unique products, not the two masks independently.
            index,inv=np.unique(q[use],return_inverse=True)
            win=(d[use]>0).astype(float)
            counts=np.bincount(inv)
            credit=np.bincount(inv,weights=win)
            rng=np.random.default_rng(3049)
            boot=[]
            if len(index):
                for j in range(20):
                    x=rng.integers(len(index),size=(100,len(index)))
                    boot.extend(credit[x].sum(1)/counts[x].sum(1))
            z.append([int(use.sum()),float(win.mean()) if len(win) else None,
                      np.round(np.percentile(boot,[2.5,97.5]),4).tolist() if boot else None])
        out[label]=z
        print(label,z[0],flush=True)
    def features(a,x):
        qset=set(int(t) for t in a.reshape(-1) if t>103)
        doc=set(int(t) for t in x if t>103)
        weight=lambda s:sum(float(idf[t])**2 for t in s)
        matched=weight(qset&doc)
        length=weight(doc)
        return matched,matched/np.sqrt(length+1),-length
    for tag,a,b in [('compressed',chosen,picked),('prefix',head,listing)]:
        t=np.array([[features(x,y) for y in row] for x,row in zip(a,b)])
        for i,kind in enumerate(['mass','normalized','short']):add(tag+'_'+kind,t[:,:,i])
    # An overlap can be recovered by higher resolution on either side.
    vals=[]
    for a,b,x,y in zip(head,chosen,listing,picked):
        full=set(int(t) for t in a.flat if t>103)
        short=set(int(t) for t in b.flat if t>103)
        vals.append([sum(float(idf[t])**2 for t in (full&set(m))-(short&set(n)))
                     for m,n in zip(x,y)])
    add('dropped_match',np.array(vals))
    def bigrams(a):
        return {(u,v) for x in a for u,v in zip(x,x[1:]) if u>103 and v>103}
    def phrase(x,y):
        return sum(float(idf[u]*idf[v]) for u,v in bigrams(x)&bigrams([y]))
    add('ordered_phrase',np.array([[phrase(a,b) for b in row] for a,row in zip(head,listing)]))
    add('prior',np.c_[gap,np.zeros_like(gap)])
    dest.write_text(json.dumps(out,indent=2),encoding='utf8')

if __name__=='__main__':run()

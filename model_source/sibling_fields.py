"""Fixed-effect translation operator per exclusion plan. Fit on donated items only."""
import time,numpy as np
from aspect_center import estimate,donors,allowed,verified,unit,individual,vectors,design,N,threadpool_limits
from aspect_title import read_title
from aspect_fields import DIR,save,REV
from nest_windows import pools

def where(omit):
    return DIR/('within'+''.join(map(str,omit))+'.npz')

def run():
    verified()
    if all(where(s).exists() for s in pools()):return
    g,f,tr,b,h=design()
    labels=donors()
    obs=individual()[0]
    buyers=unit(unit(obs-obs[f[:N]==0].mean((0,1))).mean(1))
    original=vectors('passage',50000)
    title=read_title()
    doc=[unit(x-x.mean(0)) for x in (original,title)]
    for o in pools():
        path=where(o)
        if path.exists():continue
        t=time.perf_counter()
        src=allowed(o)
        assert np.isin(f[src],[0,1,2]).all() and (labels[src]>=0).all()
        for fold in o:assert not np.intersect1d(g[src],g[tr[b[tr]==fold]]).size
        coef=[];center=[]
        for d in doc:
            pair,mx,my=estimate(d[g[src]],buyers[src],labels[src])
            coef.append(np.stack(pair))
            center.append(mx)
        valid=np.bincount(labels[src],minlength=500)>0
        eligible=tr[np.isin(b[tr],o)] if len(o) else np.where(f==3)[0]
        assert not np.intersect1d(g[eligible],g[src]).size
        pick=buyers[eligible]@unit(my).T
        pick[:,~valid]=-np.inf
        # Estimate one background per query, from its own reviews. Nothing is
        # estimated on pooled held inputs. Only eligible held rows will be read.
        chosen=np.full(N,-1,dtype=np.int32)
        chosen[eligible]=pick.argmax(1)
        save(path,source=src,operators=np.asarray(coef,dtype='f'),mx=np.asarray(center),
             my=my,group=chosen,revision=REV,seconds=time.perf_counter()-t)
        print('omitted',len(o),len(src),round(time.perf_counter()-t,1),flush=True)

if __name__=='__main__':
    with threadpool_limits(4):run()

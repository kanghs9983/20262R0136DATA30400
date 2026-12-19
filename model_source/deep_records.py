"""One nested reader per product, with two matched exposure masks."""
import numpy as np
import torch
from deep_inputs import CACHE,evidence
from deep_mirrors import ROOT,mirror,pairs,split,training,check,sha,design
from graph_full_run import graph,base,read,SOURCE,FILE as RACE,ADDED
from graph_link_eval import LOCK as LINK,slates
from graph_tournament import take

ROUTES=['race','link']
def reader():
    rd=graph()
    z=np.load(CACHE)
    assert z['proof'].tolist()==evidence()
    keys=np.r_[rd.keys,z['keys']]
    ix=keys.argsort()
    rd.keys=keys[ix]
    rd.x=np.concatenate((rd.x,z['x']))[ix]
    assert (np.diff(rd.keys)>0).all() and np.isfinite(rd.x).all()
    return rd

def provenance(i):
    return [sha(f) for f in (ADDED,CACHE,*[mirror(i,u) for u in pairs(i)])]

def train_rows(i):
    g,_,tr,b,h=design()
    q,p,_,k=block=training(i)
    assert np.array_equal(q,np.tile(tr[b[tr]!=i],2))
    assert not np.intersect1d(g[q],g[tr[b[tr]==i]]).size
    s=np.full(p.shape,np.nan,'f')
    for u in pairs(i):
        fit,ev=split(i,u,block)
        z=check(i,u,fit,ev)
        assert np.array_equal(q[h[q]==u],z['ev'])
        s[h[q]==u]=z['scores']
    assert np.isfinite(s).all()
    pos=(p==g[q,None])&~k
    keep=pos.any(1)&((~k).sum(1)>1)
    assert np.unique(g[q[keep]]).size==keep.sum()
    y=pos[keep].argmax(1)
    return q[keep],p[keep],k[keep],s[keep],y

@torch.no_grad()
def prepared(rd,q,p,k,s):
    # Limit quadratic scratch buffers and avoid holding all graphs twice in VRAM.
    parts=[]
    for j in range(0,len(q),96):
        sl=slice(j,j+96)
        panel=rd.panel(q[sl],p[sl],k[sl],s[sl])
        parts.append(tuple(x.cpu() for x in take(panel,'graph_mlp')))
        del panel
    return tuple(torch.cat(x).cuda() for x in zip(*parts))

def routes():
    _,_,tr,b,_=design()
    for f,name in [(RACE,'result'),(LINK,'outcome')]:
        assert sha(f)==read(f.parent/(name+'.json'))['source']
    a=np.load(SOURCE)
    q,p,k=[a[t] for t in ('q','p','k')]
    assert np.array_equal(q,np.tile(tr,2))
    s=np.full(p.shape,np.nan,'f')
    for i in range(4):
        ix=b[q]==i
        s[ix]=base(i,q[ix],p[ix])[1]
    r=np.load(RACE)
    l=np.load(LINK)
    v,t,w,_,x=slates()
    assert all(np.array_equal(q,other) for other in (r['q'],l['q'],v))
    def canon(p,k):
        return np.sort(2*p+k,axis=1)
    assert np.array_equal(canon(p,k),canon(t,w))
    for tag,products,mask,score,order in zip(ROUTES,(p,t),(k,w),(s,x),(r['orders'][1],l['orders'])):
        assert np.array_equal(order[1],np.argsort(-score,axis=1,kind='stable'))
        yield tag,q,products,mask,score,order[:3]

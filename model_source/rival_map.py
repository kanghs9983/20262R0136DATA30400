"""Outcome-only audit. Both readers have to nominate the rival before
a label is used. Never write pair identities or masks into learning data."""
import numpy as np
from donor_tilt import (D as DONOR,R,V,TAGS,PRIMARY,combined,slate,graph,
                        design,sha,threadpool_limits,read)
from donor_tail import FILE,EXTRA,ADDED,CACHE
from scope_decision import record
D=R/'rival_map'
D.mkdir(exist_ok=True)

def relations():
    a=[np.load(f) for f in [FILE,EXTRA,ADDED,CACHE]]
    keys=np.concatenate([z['keys'] for z in a])
    order=keys.argsort()
    return keys[order],np.concatenate([z['x'] for z in a])[order]

def run():
    g,_,tr,b,h=design()
    a=np.load(slate('race'))
    q,p,k=[a[w] for w in ['q','p','k']]
    assert np.array_equal(q,np.tile(tr,2))
    histories=[];targets=[]
    out={}
    for name,tag in [('race','factorial'),('link','link')]:
        assert sha(combined(name))==read(DONOR/(tag+'.json'))['source']
        z=np.load(combined(name))
        assert z['primary']==PRIMARY and z['tags'].tolist()==TAGS
        assert np.array_equal(q,z['q'])
        top=z['pred'][TAGS.index(PRIMARY)]
        histories.append(top)
        targets.append((top==g[q,None]).any(1))
    same=(histories[0][:,:,None]==histories[1][:,None,:]).any(2)
    src=np.load(graph('race'))
    s=src['raw'][-1]
    loc=(histories[0][:,:,None]==p[:,None,:])
    cold=loc.any(2)&~np.take_along_axis(k,loc.argmax(2),1)
    valid=cold&same
    # The last jointly selected challenger is the weakest common incumbent.
    pick=np.where(valid,np.arange(10)[None],-1).max(1)
    idx=np.arange(len(q))
    t=histories[0][idx,pick]
    chosen=loc.argmax(2)[idx,pick]
    y=(p==g[q,None])&~k
    level=np.where(y.any(1),np.take_along_axis(y,src['orders'][-1],1).argmax(1)+1,301)
    missed=y.any(1)&~(targets[0]|targets[1])
    assert np.array_equal(missed.reshape(2,-1).sum(1),[876,873])
    keys,edges=relations()
    def block(row,doc):
        v=q[row].astype('i8')*50000+doc
        j=np.searchsorted(keys,v)
        assert np.array_equal(v,keys[j])
        return edges[j].astype(float)
    gain=np.zeros(len(q),bool)
    for v,ix in zip(V,np.split(idx,2)):
        bins={}
        for ll,rr in [(1,300),(11,20),(21,50),(51,300)]:
            use=ix[missed[ix]&(level[ix]>=ll)&(level[ix]<=rr)]
            r=use[pick[use]>=0]
            x=block(r,g[q[r]])
            w=block(r,t[r])
            gap=s[r,chosen[r]]-s[r,y[r].argmax(1)]
            assert gap.min()>=-1.e-4
            # Positive difference means the missed true item had stronger
            # support than the common incumbent at that reviewer or group.
            dense=(x[:,:,:2]-w[:,:,:2]).mean(2)
            mass=(x[:,:,[2,5]]-w[:,:,[2,5]]).sum(2)
            wins=lambda u:(u>1.e-6).sum(1)
            unit=(dense>0)&(mass>0)
            strong=(dense.mean(1)>0)&(mass.mean(1)>0)
            gain[r]=strong
            m=dict(both_miss=int(len(use)),common_challenger=int(len(r)),
                gap=float(np.median(gap)),semantic_majority=int((wins(dense)>=3).sum()),
                semantic_mean=int((dense.mean(1)>0).sum()),lexical_mean=int((mass.mean(1)>0).sum()),
                both_mean=int(strong.sum()),both_one=int(unit.any(1).sum()),
                both_two=int((unit.sum(1)>=2).sum()),both_zero=int((~unit.any(1)).sum()),
                all_five_semantic=int((wins(dense)==5).sum()))
            bins[str(ll)]=m
            if ll in (1,21):print(v,ll,m,flush=True)
        out[v]=bins
    path=D/'audit.json'
    if path.exists():assert read(path)==out
    else:record(path,out)

if __name__=='__main__':
    with threadpool_limits(2):run()

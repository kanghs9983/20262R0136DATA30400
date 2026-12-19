"""Product-omitted diagnostics. Never expose the answer masks to a scorer."""
import hashlib,json
from pathlib import Path
import numpy as np
R=Path('outputs')
D=R/'omitted_readers'
D.mkdir(exist_ok=True)
V=('main','alternate')
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def locked(p,digest):
    assert sha(p)==digest
    return np.load(p)

def panels():
    data=np.load(R/'oof_race/slate_train.npz')
    q,p,k=(data[t] for t in ('q','p','k'))
    g=np.load(R/'v257_local_index/layout.npz')['gold']
    n=len(q)//2
    assert n==7679 and np.array_equal(q[:n],q[n:]) and len(np.unique(g[q]))==n
    assert not np.isin(g[q],g[-4800:]).any()
    warm=np.zeros(len(q),bool)
    for v,view in enumerate(V):
        filled=np.zeros(n,bool)
        for j in range(8):
            z=np.load(R/f'strong_reconstruction/{view}{j}.npz')
            idx=np.searchsorted(q[:n],z['q'])
            assert np.array_equal(q[idx],z['q']) and not filled[idx].any()
            filled[idx]=True
            ix=idx+v*n
            registered=np.zeros(50000,bool)
            registered[g[z['bank']]]=True
            assert np.array_equal(registered[p[ix]],k[ix])
            warm[ix]=registered[g[q[ix]]]
        assert filled.all()
    assert np.all(warm[:n]!=warm[n:])
    return q,p,k,warm,g[q]

def readers(q,p,k):
    for name,folder in zip(['race','link'],['oof_race','linked_memory']):
        data=np.load(R/f'{folder}/slate_train.npz')
        pp,kk=data['p'],data['k']
        assert np.array_equal(q,data['q'])
        reorder=np.take_along_axis(p.argsort(1),pp.argsort(1).argsort(1),1)
        assert np.array_equal(pp,np.take_along_axis(p,reorder,1))
        assert np.array_equal(kk,np.take_along_axis(k,reorder,1))
        deep=R/'deep_graph'
        z=locked(deep/(name+'.npz'),read(deep/'result.json')[name]['source'])
        assert np.array_equal(q,z['q'])
        for t,o in zip(z['tags'],z['orders']):
            if t in ('sibling_map','full','transfer','deep'):
                yield name+'_'+t,np.take_along_axis(reorder,o,1)
        cp=R/'coupled_graph'
        proof=read(cp/'result.json')[name]['provenance']
        out=np.full(p.shape,-1,'i2')
        for i,digest in enumerate(proof):
            a=locked(cp/(name+str(i)+'.npz'),digest)
            ix=np.isin(q,a['q'])
            assert np.array_equal(q[ix],a['q']) and (out[ix]==-1).all()
            out[ix]=np.take_along_axis(reorder[ix],a['orders'][-1],1)
        assert (out>=0).all()
        yield name+'_joint',out

def run():
    q,p,k,warm,gold=panels()
    pos=p==gold[:,None]
    allr={};with_role={};nseat={}
    for method,order in readers(q,p,k):
        assert (np.sort(order,axis=1)==np.arange(300)).all()
        y=np.take_along_axis(pos,order,1)
        ok=np.take_along_axis(k,order,1)==warm[:,None]
        assert not (y&~ok).any()
        allr[method]=np.where(y.any(1),1+y.argmax(1),301)
        with_role[method]=np.where(y.any(1),(y*ok.cumsum(1)).sum(1),301)
        nseat[method]=ok[:,:10].sum(1)
    r=np.stack(list(allr.values()))
    same=np.stack(list(with_role.values()))
    total=np.stack(list(nseat.values()))
    assert np.array_equal(same<=total,r<=10)
    tags=list(allr)
    base=tags.index('race_deep')
    out={'tags':tags,'anchor':tags[base]}
    for tag,idx in zip(V,np.split(np.arange(len(q)),2)):
        info={}
        for status in ['warm','cold']:
            choose=idx[warm[idx]==(status=='warm')]
            a=r[:,choose]
            hit=a<=10
            best=hit.any(0)
            lost=~hit[base]
            unique=hit&(hit.sum(0)==1)
            missing=a[base]>300
            slot=(same[:,choose].min(0)<=10)&~best
            hard=(~missing)&~slot&~best
            assert (missing.astype(int)+slot+hard+best==1).all()
            bins={}
            for l,h in [(11,20),(21,50),(51,300)]:
                sel=(a[base]>=l)&(a[base]<=h)
                bins[str(l)]=[int((sel&v).sum()) for v in [sel,best,slot,hard]]
            info[status]=dict(n=len(choose),hits=hit.sum(1).tolist(),union=int(best.sum()),
                    losses=int(lost.sum()),missing=int(missing.sum()),slot_only=int(slot.sum()),
                    shared_miss=int(hard.sum()),by_rank=bins,unique=unique.sum(1).tolist(),
                    additions=(hit&lost).sum(1).tolist(),danger=(~hit&~lost).sum(1).tolist(),
                    any_loss=int((~hit.all(0)&~lost).sum()))
            print(tag,status,{x:info[status][x] for x in ('n','losses','union','missing','slot_only','shared_miss','by_rank','any_loss')})
        out[tag]=info
    f=D/'overlap.json'
    if f.exists():assert read(f)==out
    else:f.write_text(json.dumps(out,indent=2),encoding='utf-8')

if __name__=='__main__':run()

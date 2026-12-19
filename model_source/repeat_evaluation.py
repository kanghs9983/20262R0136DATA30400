"""Compare unmodified buyer decisions on the remaining 5759 training products."""
import time,sys
import numpy as np
from repeat_buyer import HOME,design,sha,source,checkpoint,scores,panel,INDEX,TAG,commit,threadpool_limits
from frontier_select import base,NAMES,DEST,JOINT,V,place,banks,save,check_prior
from frontier_audit import assess
TAGS=['c21','all_visible',TAG]
CMD='python repeat_panel.py && python repeat_buyer.py && python repeat_evaluation.py'
def path(mode):return HOME/f'{mode}.npz'

def freeze(verify,mode='repeat',tags=TAGS,output=path,loader=None):
    tic=time.perf_counter()
    check_prior(True)
    g,_,tr,b,h=design()
    use={'repeat':b[tr]!=0,'all':np.ones(len(tr),bool),'pilot':b[tr]==0}[mode]
    q=tr[use]
    m=len(q)
    ix=np.flatnonzero(np.tile(use,2))
    now=np.load(DEST);start=np.load(JOINT)
    src=np.load(INDEX)
    assert np.array_equal(src['q'],tr)
    assert np.array_equal(now['q'][ix],np.tile(q,2)) and np.array_equal(start['q'][ix],np.tile(q,2))
    p=src['p'][use];valid=src['ok'][use]
    mask,dig=banks()
    can=np.vstack([valid&~mask[v,4,h[q,None],p] for v in range(2)])
    pack=dict(q=q,where=ix,candidates=p,valid=valid,eligible=can,tags=tags)
    order=np.tile(p,(4,1))
    choice=np.full((len(tags)-1,4*m,10),-1,'i')
    budget=np.zeros((len(tags),2))
    files=[sha(DEST),sha(JOINT),*dig]
    secs=peak=0.
    for i in np.unique(b[q]):
        a=panel(i)
        held=b[q]==i
        count=held.sum()
        rows=np.tile(held,4)
        off=len(tr)-count
        files.extend(source(i))
        secs+=float(a['seconds'])
        assert np.array_equal(tr[a['seq'][off:]],np.tile(q[held],4))
        yes=a['live'][off:]
        np.testing.assert_array_equal(yes,np.tile(can[np.tile(held,2)],(2,1)))
        for j,t in enumerate(tags[1:]):
            if t=='all_visible':s=a['bids'][off:,:,1]
            else:
                pred,model=(scores(i,t),checkpoint(i,t)) if loader is None else loader(i,t)
                z=np.load(pred)
                assert z['origin']==sha(model)
                files.extend([sha(model),sha(pred)])
                budget[j+1]+=[float(z['fit']),float(z['seconds'])]
                peak=max(peak,float(z['peak']))
                s=z['s']
            assert s.shape==yes.shape and np.isfinite(s).all()
            best=np.argsort(-np.where(yes,s,-np.inf),1,kind='stable')[:,:10]
            choice[j,rows]=np.take_along_axis(order[rows],best,1)
    assert (choice>=0).all()
    for n,choices in zip(NAMES,np.split(choice,2,axis=1)):
        w=start[n+'_warm'][-1,ix]
        size=start[n+'_count'][-1,ix]
        active=np.load(base.dest(n))['active'][ix]
        anchor=now[n][-1,ix]
        fixed=place(w,np.full_like(w,50000)+np.arange(10,dtype='i'),active,size)<50000
        lists=np.stack([place(w,c,active,size) for c in choices])
        assert (anchor[fixed]==lists[:,fixed]).all()
        assert (np.diff(np.sort(lists,2),axis=2)>0).all()
        pack[n]=np.concatenate([anchor[None],lists])
        pack[n+'_warm']=w
        pack[n+'_count']=size
    pack.update(proof=files,peak=peak,time=budget)
    file=output(mode)
    if file.exists():
        a=np.load(file)
        for k,v in pack.items():np.testing.assert_array_equal(a[k],v)
    else:
        assert not verify
        save(file,**pack,seconds=time.perf_counter()-tic+secs,commit=commit())

def screen(r):
    return r['race']['paired'][TAG][0]>0 and min(r[n][v][TAG]['net'] for n in NAMES for v in V)>0
if __name__=='__main__':
    verify='--verify' in sys.argv
    with threadpool_limits(2):
        freeze(verify)
        assess('repeat',verify,path=path,tags=TAGS,name='buyer',cmd=CMD,screen=screen)

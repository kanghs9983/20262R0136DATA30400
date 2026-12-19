"""Where does the last reader encounter different rivals?
Pair EXACTLY the same products and views across two-out / one-out / deployed slates.
Each product occurs thrice per view here. This is a descriptive audit only."""
import numpy as np
from scope_fit import design,D,RACE,train_inputs,rank,threadpool_limits
from strong_match import common,bins
from bridge_fit import BASE
from scope_decision import record,read

def measure(truth,x,y):
    p,s,k=x
    other,t,known=y
    a,b=rank(truth,p),rank(truth,other)
    ix=np.arange(len(p))
    mid=(b>=11)&(b<=50)
    cold=mid&~known[ix,np.minimum(49,b-1)]
    count=common(p[:,:10],other[:,:10])
    errors=count&(p[:,:10]!=truth[:,None])
    def gap(r,z):return z[:,9]-z[ix,np.minimum(49,r-1)]
    m=mid&(a<=50)
    ok=(a<=50)&(b<=50)
    return dict(n=len(a),from_bins=bins(a),to_bins=bins(b),
        from_hits=int((a<=10).sum()),to_hits=int((b<=10).sum()),
        common=float(count.sum(1).mean()),common_wrong=float(errors.sum(1).mean()),
        cold_wrong=float(errors[cold].sum(1).mean()),cold_mid=int(cold.sum()),
        mid_shared=int(((a>=11)&(a<=50)&cold).sum()),
        mid_change=int(np.sum((a<=10)&cold)),
        gap_both_n=int(m.sum()),median_gap_both=[float(np.median(z[m])) for z in (gap(a,s),gap(b,t))],
        anchor_mae=float(np.abs(gap(a,s)-gap(b,t))[ok].mean()),
        ref_at10=[float(z[:,:10].sum(1).mean()) for z in [k,known]],
        availability_change=float(np.mean(k[ix[ok],a[ok]-1]!=known[ix[ok],b[ok]-1])))

def audit():
    path=D/'shift.json'
    if path.exists():return read(path)
    g,f,tr,b,h=design()
    x=np.load(BASE/'panel.npz')
    use=np.flatnonzero(h[x['rows']]<8)
    raw=tuple(x[z][use,:50] for z in ['p','s','k'])
    deployed=np.load(RACE/'slate_train.npz')
    assert np.array_equal(x['rows'][use],deployed['q']) and np.array_equal(deployed['q'],np.tile(tr,2))
    end=tuple(deployed[z][:,:50] for z in ['p','prior','k'])
    q,p,s,k=[np.concatenate(a) for a in zip(*(train_inputs(i) for i in range(4)))]
    # train_inputs puts both views next to each other in every block.
    views=np.repeat(np.tile([0,1],4),np.repeat([len(tr)-np.sum(b[tr]==i) for i in range(4)],2))
    ids=np.searchsorted(tr,q)+len(tr)*views
    assert np.array_equal(deployed['q'][ids],q) and (np.bincount(ids)==3).all()
    mids=tuple(a[ids] for a in raw)
    final=tuple(a[ids] for a in end)
    out={}
    for name,v in [('main',0),('alternate',1)]:
        out[name]={}
        sel=views==v
        for key,src,dst in [('bank_and_judge',(p,s,k),mids),('intermediate_decoder',mids,final),
                            ('whole_shift',(p,s,k),final)]:
            z=measure(g[q[sel]],tuple(x[sel] for x in src),tuple(x[sel] for x in dst))
            assert z['availability_change']==0.
            out[name][key]=z
            print(name,key,np.round([z['common'],z['common_wrong'],z['cold_wrong'],
                 z['anchor_mae'],*z['median_gap_both']],3),z['mid_shared'],z['cold_mid'])
    return record(path,out)
if __name__=='__main__':
    with threadpool_limits(2):audit()

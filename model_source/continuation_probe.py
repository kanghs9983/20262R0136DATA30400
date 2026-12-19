"""Only an omitted-product score test. No learner consumes the aggregate,
targets, missed-rank slices, or negative control outputs."""
import numpy as np
from scipy.special import softmax
from continuation_fields import CACHE,D,sources,sha,threadpool_limits
from support_frontier import panels,ROUTES,V,slate,rank,read,REPORT,record,dest,ANCHOR,kernel,FILE
from graph_inputs import key
from scope_data import design

SUMMARY=D/'probe.json'
def evidence(keys,data,lex,q,p,k,count):
    code=key(q,p)
    idx=keys.searchsorted(code).clip(max=len(keys)-1)
    assert np.array_equal(keys[idx[~k]],code[~k])
    z=data[idx]
    head,late,novel=[z[:,:,i] for i in range(3)]
    # Candidate, five reviews, title/passage. Summarize control features
    # using both the whole prefix and the subset of reviewed items with tails.
    live=count>0
    n=live.sum(1).clip(min=1)
    def among(x):return (x*live[:,None,:,None]).sum(2)/n[:,None,None]
    full=np.concatenate([lex[idx],head.mean(2),head.max(2),among(head),among(late-novel)],2)
    signal=among(novel).mean(-1)
    return full,signal

def score(x,y,prior,keep,true):
    n=(true&keep).any(1)
    u=x[n]
    s=np.where(keep[n],prior[n],-np.inf)
    target=true[n]
    w=softmax(s.astype(float),axis=1)
    a=np.concatenate([np.where(keep[n],s,0)[:,:,None],u,y[n,:,None]],2)
    valid=keep[n]
    center=(a-np.einsum('bi,bij->bj',w,a)[:,None])[valid].astype('d')
    H=center.T@(w[valid][:,None]*center)
    obs=center[target[valid]]
    delta=np.linalg.lstsq(H[:-1,:-1],H[:-1,-1],rcond=1.e-8)[0]
    grad=obs[:,-1]-obs[:,:-1]@delta
    return dict(n=len(grad),gain=float(grad.mean()),se=float(grad.std(ddof=1)/np.sqrt(len(grad))),
                z=float(grad.mean()/(grad.std(ddof=1)/np.sqrt(len(grad)))))
def run():
    a=np.load(CACHE)
    assert a['proof'].tolist()==sources()
    keys,data,lex,counts=(a[z] for z in ['keys','dense','lexical','count'])
    g,_,tr,b,_=design()
    assert np.array_equal(tr,a['q'])
    q,p,k,w,gold=panels()
    assert np.array_equal(q,np.tile(tr,2))
    depth=rank(gold,np.take_along_axis(p,np.load(ANCHOR)['orders'][-1],1))
    missed=(~w)&(depth>=21)&(depth<=50)
    for route in ROUTES:
        assert read(REPORT)[route]['sha']==sha(dest(route))
        assert read(kernel.REPORT)[route]['sha']==sha(kernel.dest(route))
        for top in (np.load(dest(route))['pred'][[0,1,-1]],np.load(kernel.dest(route))['pred'][-1:],
                    np.load(FILE)[route][-1:]):
            missed&=~(top==gold[None,:,None]).any((0,2))
    assert missed.reshape(2,-1).sum(1).tolist()==[367,382]
    outcome={'features':sha(CACHE)}
    for route in ROUTES:
        z=np.load(dest(route))
        a=np.load(slate(route))
        assert np.array_equal(q,a['q']) and np.array_equal(q,z['q'])
        p,k=a['p'],a['k']
        y=(p==gold[:,None])&~k
        top=z['pred'][0];base=z['values'][[0,1]]
        cold=~z['active']
        last=np.where(cold,np.arange(10),-1).max(1)
        out={}
        for v,ix in zip(V,np.split(np.arange(len(q)),2)):
            selected=ix[y[ix].any(1)&(counts.sum(1)>0)]
            # Only target-independent arrays up to this point are used to
            # score the items. Conditioning on a target slice is diagnostic.
            x,t=evidence(keys,data,lex,q[selected],p[selected],k[selected],counts[selected%len(tr)])
            arm={}
            for tag,s in zip(('combined','duel'),base[:,selected]):
                mask=~k[selected]
                r=np.where(mask,-s,np.inf).argsort(1,kind='stable').argsort(1)+1
                for pop,keep in [('all',mask),('boundary',mask&(r>=6)&(r<=50))]:
                    arm[tag+'_'+pop]=score(x,t,s,keep,y[selected])
            i=np.flatnonzero(missed[selected]&(last[selected]>=0))
            arow=selected[i]
            rival=top[arow,last[arow]]
            col=(p[arow]==rival[:,None])&~k[arow]
            assert col.sum()==len(i)
            margin=t[i][y[arow]]-t[i][col]
            arm['missed_with_tail']=int(missed[selected].sum())
            arm['actual_rival']=[len(i),int((margin>0).sum()),int((margin<0).sum())]
            print(route,v,'z',*[round(arm[key]['z'],2) for key in list(arm)[:4]],
                  'mid / favorable / adverse',arm['actual_rival'],flush=True)
            out[v]=arm
            del x,t
        outcome[route]=out
    outcome['advance']=all(outcome[n][v]['combined_all']['z']>1.96 and
             outcome[n][v]['combined_boundary']['z']>0 and outcome[n][v]['duel_boundary']['z']>0
             for n in ROUTES for v in V)
    if SUMMARY.exists():assert read(SUMMARY)==outcome
    else:record(SUMMARY,outcome)
    print('train',outcome['advance'])

if __name__=='__main__':
    with threadpool_limits(2):run()

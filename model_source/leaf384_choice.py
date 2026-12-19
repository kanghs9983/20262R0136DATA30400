"""C148 update at identical capacity. No test query features at decision time."""
from pathlib import Path
import sys,time
import numpy as np
import torch
from scipy.special import log_softmax
from leaf384_data import P,TOK,PRI,ROOT,proof,sha,save,commit,threadpool_limits,partition,design
from leaf384_score import cache,blocks,source,CK
from endpoint_trial import F,DIR,task,measure,rank,ci,contrast,read,record,register
from buyer_population import fit
from seller_reader import file,TAU,data
from dissent_reader import prediction

PRE=ROOT/'leaf384_priors.npz'
DEC=ROOT/'leaf384_final.npz'
REPORT=F/'leaf384_final.json'
TAGS=['joint','substitute','integrate']
CMD='python leaf384_data.py && python leaf384_train.py && python leaf384_score.py && python leaf384_choice.py'

def prep(check):
    z=np.load(P)
    ds=task(2)
    assert z['proof'].tolist()==proof() and sha(PRI)==read(F/'listing_panel_2_decision.json')['seal']
    old=np.load(PRI)
    tr,q=partition(2)
    assert np.array_equal(z['q'],q) and np.array_equal(ds['q'],q)
    assert old['tags'][-1]=='joint' and old['tags'][0]=='c113'
    assert sha(file(2)) in old['proof'] and sha(prediction(2,'repeat')) in old['proof']
    h=ds['fold']
    review=data(tr)[q].mean(1)
    p=z['p']
    cap=z['cap']
    assert not np.isin(p,design()[0][tr]).any()
    buyer=np.load(prediction(2,'repeat'))['u']-ds['learned']
    prior=np.load(file(2))['v']
    w=np.empty((2,len(q)),'d')
    original=np.empty(p.shape,'d')
    evidence=np.empty_like(original)
    for k in range(2):
        pos=z['slots'][k]
        gallery=ds['items'][k]
        np.testing.assert_array_equal(p[k],np.take_along_axis(gallery,pos,1))
        base=log_softmax(ds['logits'][k].astype('d'),1)
        y=ds['y'][k]
        price=TAU*measure(review,prior,gallery)
        x=np.stack([measure(ds['base'],ds['cat'],gallery),measure(ds['learned'],ds['cat'],gallery),
                    measure(buyer,ds['cat'],gallery),price],2).astype('d')
        x-=x.mean(1,keepdims=True)
        frozen=base.copy()
        for j in np.unique(h):
            here=h==j
            other=(h==(j^1))&y.any(1)
            assert not (here&other).any() and other.sum()>200
            a=fit(base[other],x[other],y[other],np.ones_like(y[other]))
            frozen[here]+=x[here]@a
            w[k,here]=a[-1]
        np.testing.assert_allclose(old['scores'][k,-1],frozen,atol=1.e-8,rtol=1.e-9)
        original[k]=np.take_along_axis(frozen,pos,1)
        evidence[k]=np.take_along_axis(price,pos,1)
        assert (np.diff(original[k],axis=1)<=0).all()
        before=old['top'][k,-1]
        assert ((before[:,:,None]==p[k,:,None,:]).any(1)==(np.arange(14)<cap[k,:,None])).all()
    results=dict(q=q,w=w,base=original,evidence=evidence,review=review,
                 sources=[sha(P),sha(PRI),sha(Path(__file__)),sha(file(2)),sha(prediction(2,'repeat'))])
    if PRE.exists():
        obj=np.load(PRE)
        for k,v in results.items():np.testing.assert_array_equal(obj[k],v)
    else:
        assert not check
        save(PRE,**results,commit=commit())
    print('exact C143 calibration replay',len(q),flush=True)

def choose(old,p,cap,values):
    row,col,seat=np.where(old[:,:,None]==p[:,None,:])
    np.testing.assert_array_equal(np.bincount(row,minlength=len(old)),cap)
    assert (seat<cap[row]).all()
    out=np.broadcast_to(old,(len(values),*old.shape)).copy()
    for j,order in enumerate(np.argsort(-values,axis=2,kind='stable')):
        out[j,row,col]=p[row,order[row,seat]]
    np.testing.assert_array_equal(out[0],old)
    assert (np.diff(np.sort(out,axis=2),axis=2)>0).all()
    return out

def evaluate(check):
    tic=time.perf_counter()
    z=np.load(P)
    frozen=np.load(PRE)
    old=np.load(PRI)
    assert frozen['sources'].tolist()==[sha(P),sha(PRI),sha(Path(__file__)),sha(file(2)),sha(prediction(2,'repeat'))]
    sig=source()
    qs=[]
    docs=np.zeros((50000,1024),'f')
    avail=np.zeros(50000,bool)
    ck=torch.load(CK,map_location='cpu',weights_only=True)
    peak=ck['peak']
    sec=0.
    proofset=[sha(PRE),sha(CK)]
    for j,(rows,ids) in enumerate(blocks()):
        if not cache(j).exists():
            assert j==1
            break
        cur=np.load(cache(j))
        assert cur['source'].tolist()==sig and np.array_equal(rows,cur['rows']) and np.array_equal(ids,cur['ids'])
        assert not avail[ids].any()
        docs[ids]=cur['x']
        avail[ids]=True
        sec+=float(cur['seconds'])
        peak=max(peak,float(cur['peak']))
        qs.append(rows)
        proofset.append(sha(cache(j)))
    ix=np.sort(np.concatenate(qs))
    assert len(np.unique(ix))==len(ix)
    q=z['q'][ix]
    result=[]
    for k in range(2):
        p=z['p'][k,ix]
        cap=z['cap'][k,ix]
        live=z['alive'][k,ix]
        assert avail[p[live]].all()
        menu=live.copy()
        menu[cap==0,0]=True
        prior=frozen['base'][k,ix]
        price=TAU*measure(frozen['review'][ix],docs,p)
        cost=frozen['w'][k,ix,None]*(price-frozen['evidence'][k,ix])
        cost[~live]=0.
        a=log_softmax(np.where(menu,prior,-np.inf),1)
        b=log_softmax(np.where(menu,prior+cost,-np.inf),1)
        mix=np.logaddexp(a,b)-np.log(2.)
        score=np.stack([a,b,mix])
        top=choose(old['top'][k,-1,ix],p,cap,score)
        for m in range(0,len(q),121):
            single=choose(old['top'][k,-1,ix[m:m+1]],p[m:m+1],cap[m:m+1],score[:,m:m+1])
            np.testing.assert_array_equal(single,top[:,m:m+1])
        result.append(top)
    lists=np.stack(result)
    if DEC.exists():
        js=np.load(DEC)
        assert js['sources'].tolist()==proofset
        np.testing.assert_array_equal(js['q'],q)
        np.testing.assert_array_equal(js['top'],lists)
    else:
        assert not check
        save(DEC,q=q,top=lists,sources=proofset,seconds=sec+time.perf_counter()-tic,commit=commit())
    # No evaluation label participates in inference or selecting evaluation rows.
    g=design()[0][q]
    assert not np.isin(g,z['targets']).any()
    info=dict(seal=sha(DEC),products=len(q),listings=int(avail.sum()),targets=len(z['targets']),
              pseudo=int(z['used'].sum()),gpu_peak_mib=peak,fit=ck['elapsed'],
              inference=float(np.load(DEC)['seconds']),beyond_256=int((np.load(TOK)['tokens'][avail,256]>0).sum()))
    delta=[]
    for k,view in enumerate(('race_main','race_alternate')):
        t=lists[k]
        r=np.stack([rank(g,row) for row in t])
        plain=old['top'][k,0,ix]
        base=rank(g,plain)
        d=(r<=10).astype(int)-(r[:1]<=10)
        delta.append(d)
        table={}
        for j,label in enumerate(TAGS):
            entry=contrast((r[j],t[j]),(r[0],t[0]))
            entry.update(against_c113=contrast((r[j],t[j]),(base,plain)),r10=float((r[j]<=10).mean()))
            table[label]=entry
        info[view]=table
        print(view,[(e['hits'],e['new'],e['lost'],e['net'],e['against_c113']['net'],e['changes']) for e in table.values()],flush=True)
        register(out=F/('leaf384_'+view+'.json'),key='leaf384_'+view+'_',scope='train_'+view,tags=TAGS,
                 q=q,ranks=r,width=10,notes={'result':table,'sha':info['seal']},command=CMD,
                 compute=info['fit']+info['inference'],peak=peak,check=check)
    d=np.stack(delta)
    assert (np.abs(d).sum(0)<=1).all()
    info['paired']={t:ci(d[:,j].sum(0)) for j,t in enumerate(TAGS[1:],1)}
    if REPORT.exists():assert read(REPORT)==info
    else:
        assert not check
        record(REPORT,info)
    print('cohort',len(q),info['listings'],info['beyond_256'],info['paired'],flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        check='--verify' in sys.argv
        if not PRE.exists() or check:prep(check)
        if '--prepare' not in sys.argv:evaluate(check)

"""One evaluation of the frozen arms, separating true OOF, matched reserve and transport."""
import json,subprocess
import numpy as np
from arena_input import D,N,M,K,SEED,R,split,sha,VIEWS
from arena_teacher import read
from arena_transfer import controls
from identity_probe import ci,contrast
import identity_ledger as ledger

CMD='python arena_input.py && python arena_clock.py && python arena_teacher.py && python arena_learn.py && python arena_transfer.py && python arena_eval.py'
BINS=[(1,5),(6,10),(11,20),(21,50),(51,64),(65,300),(301,301)]
def convert(p,orders,g):
    assert (np.diff(np.sort(orders,axis=-1),axis=-1)==1).all()
    ids=np.take_along_axis(p[None],orders,axis=2)
    hit=ids==g[None,:,None]
    return np.where(hit.any(2),hit.argmax(2)+1,301),ids[:,:,:10]

def metric(r,t,base,idx,k=None):
    a,b=r[:,idx],t[:,idx]
    out=[]
    for j in range(len(a)):
        m=contrast((a[j],b[j]),(a[base],b[base]))
        d=(a[j]<=10).astype(int)-(a[base]<=10)
        m['net_per_edit']=float(d.sum()/max(1,m['edits']))
        m['by_rank_n_gain_loss']={str(lo):[int(mask.sum()),int((d[mask]>0).sum()),int((d[mask]<0).sum())]
            for lo,hi in BINS for mask in [(a[base]>=lo)&(a[base]<=hi)]}
        m['detectable_net_80pct_approx']=float(2.8*np.sqrt(np.sum(d*d))) if (d!=0).any() else None
        if k is not None:
            m['net_cold_warm_absent']=[int(d[k[idx]==v].sum()) for v in (0,1,-1)]
        out.append(m)
    return out

def slots(p,k,order,g):
    # Allocation-only ceiling with within-role orders held fixed.
    labels=np.take_along_axis(k,order,1)
    yes=np.take_along_axis(p,order,1)==g[:,None]
    same=np.where(labels,labels.cumsum(1),(~labels).cumsum(1))
    miss=~yes[:,:10].any(1)
    movable=(yes&(same<=10)).any(1)&miss
    return dict(missing=int((~yes.any(1)).sum()),slot_only=int(movable.sum()),
                cold_slot_only=int((movable&~(yes&labels).any(1)).sum()),
                within_role=int(((yes&(same>10)).any(1)).sum()),
                zero_cold_slots=int(labels[:,:10].all(1).sum()),
                avg_known=float(labels[:,:10].sum(1).mean()))

def comparison(name,rows,p,s,top,r):
    g,f=split()
    lex=np.load(D/'gallery.npz')['raw'][rows]
    hit=p==g[rows,None]
    mask=(r>=21)&(r<=50)
    z=np.sort(s,axis=1)[:,-10]
    gap=z-s[np.arange(len(rows)),hit.argmax(1)]
    u=np.load(R/'v332_family/local.npz')
    titles=u['title'].astype('f')
    positive=titles[g[rows]]
    rivals=titles[top]
    sim=np.einsum('ijk,ik->ij',rivals,positive)
    return dict(n=len(rows),retrieval10=float(hit[:,:10].any(1).mean()),
        r300=float(hit.any(1).mean()),r10=float((r<=10).mean()),n_mid=int(mask.sum()),
        mid_gap=float(np.median(gap[mask])),mid_title=float(np.median(sim[mask].max(1))),
        mid_dense_delta=float(np.median((lex[:,:,1].max(1)-lex[np.arange(len(rows)),hit.argmax(1),1])[mask])),
        top_margin=float(np.median(s.max(1)-z)),available=float(np.isfinite(s).mean()))

def log(key,names,rows,r,t,parts,seconds,peak=None):
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    ledger.D=D
    ledger.register(key,CMD,rev,names,rows,r,t,parts,[0]*len(names),seconds,peak)
def measure():
    g,f=split()
    a=np.load(D/'decision.npz')
    rows,order=a['rows'],a['order']
    assert not np.intersect1d(a['train'],np.flatnonzero(f>=3)).size
    s=read()[rows]
    p=np.load(D/'gallery.npz')['p'][rows]
    width=a['scores'].shape[2]
    new=np.broadcast_to(order,(len(a['modes']),*order.shape)).copy()
    new[:,:,:width]=np.take_along_axis(order[None,:,:width],(-a['scores']).argsort(2,kind='stable'),2)
    assert np.array_equal(order,new[0])
    r,t=convert(p,new,g[rows])
    parts=dict(reserve=np.where(f[rows]==3)[0],dev_no_bank=np.where(f[rows]==4)[0])
    split_metrics={}
    out={}
    for key,ix in dict(mining=np.where(f[rows]<3)[0],**parts).items():
        split_metrics[key]=comparison(key,rows[ix],p[ix],s[ix],t[0,ix],r[0,ix])
        if key!='mining':out[key]=dict(zip(a['modes'],metric(r,t,0,ix)))
    out['routes']=split_metrics
    ix=parts['reserve']
    z=np.load(R/'identity_lab/test3.npz')
    assert np.array_equal(z['rows'],rows[ix])
    out['weak_vs_choice']=contrast((r[0,ix],t[0,ix]),(z['ranks'][0],z['top'][0]))
    # Hard-mining errors vs the old, mixed-reference route. No historical query.
    dr,dp,k,prior,logits,original=controls()
    u=np.load(D/'transport.npz')
    orders=u['order']
    assert np.array_equal(original,orders[0])
    tr,tt=convert(dp,orders,g[dr])
    hit=dp==g[dr,None]
    known=np.where(hit.any(1),(hit&k).any(1).astype(int),-1)
    subset=ledger.partitions()
    for v,j in zip(VIEWS,subset.values()):
        assert np.array_equal(rows[parts['dev_no_bank']],dr[j])
        cold=known[j]==0
        common=t[0,parts['dev_no_bank']]
        olds=tt[0,j]
        misses=(tr[0,j]>10)&cold
        topmatch=(olds[:,:,None]==common[:,None,:]).any(2).sum(1)
        pp=p[parts['dev_no_bank']]
        out[v]=dict(contrasts=dict(zip(u['names'],metric(tr,tt,0,j,known))),
            seats=slots(dp[j],k[j],original[j],g[dr[j]]),
            overlap10_mean=float(topmatch.mean()),cold_error_overlap10=float(topmatch[misses].mean()),
            r300=float(hit[j].any(1).mean()),
            role_n_hits_match_hits=[[int(mask.sum()),int((tr[0,j][mask]<=10).sum()),
               int((r[0,parts['dev_no_bank']][mask]<=10).sum())] for v0 in (0,1,-1) for mask in [known[j]==v0]],
            pool_overlap=float(np.mean([len(np.intersect1d(q,h)) for q,h in zip(pp,dp[j])])))
    deltas=(tr<=10).astype(int)-(tr[0]<=10)
    out['paired']={key:ci(d.reshape(2,800).mean(0)) for key,d in zip(u['names'],deltas)}
    out['frozen']={n:sha(D/(n+'.npz')) for n in ('decision','transport','gallery','clock','transfer')}
    out['peak_mib']=float(a['peak'])
    out['fit_s']=a['seconds'].tolist()
    out['infer_s']=a['predict'].tolist()
    (D/'results.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print('routes',[(k,round(y['r10'],5),round(y['r300'],5)) for k,y in split_metrics.items()])
    for key in parts:print(key,[(k,x['new'],x['lost'],x['net']) for k,x in out[key].items()])
    for v in VIEWS:print(v,[(k,x['net']) for k,x in out[v]['contrasts'].items()],out[v]['seats'])
    log('arena',list(a['modes']),rows,r,t,parts,float(a['seconds'].sum()+a['predict'].sum()),float(a['peak']))
    log('arena_strong',list(u['names']),dr,tr,tt,subset,float(u['seconds']))
if __name__=='__main__':measure()

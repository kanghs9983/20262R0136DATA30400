"""Frozen route comparison. The old strong path is a measurement instrument only."""
import json,time
import numpy as np
from strong_bank import D,R,N,M,K,SEED,VIEWS,OLD,design,markets,save,sha
from arena_input import threadpool_limits
from arena_transfer import controls
from arena_teacher import read
from identity_probe import ci
from arena_eval import metric
import arena_eval

CMD='python strong_bank.py && python strong_panel.py && python strong_match.py'
def rank(g,p):
    right=p==g[:,None]
    return np.where(right.any(1),1+right.argmax(1),K+1)

def role(view,p):
    return np.load(R/f'v310_exchange/dev_{view}.npz')['known'][p]
def bins(r):
    return np.histogram(r,bins=[1,6,11,21,51,101,301,302])[0].tolist()
def common(a,b):
    return (a[:,:,None]==b[:,None,:]).any(2)
def profile(g,p,s,known):
    r=rank(g,p)
    return dict(n=len(g),r300=float((r<=K).mean()),r10=float((r<=10).mean()),bins=bins(r),
        mean_memory=float(known[:,:10].sum(1).mean()),median_gap=float(np.median(s[:,0]-s[:,9])))
def align(view,g,p0,z0,p,z):
    r0,r=rank(g,p0),rank(g,p)
    k=role(view,g)
    coldmiss=(r0>10)&(r0<=300)&~k
    mid=(r0>20)&(r0<=50)&~k
    width=common(p0[:,:10],p[:,:10])
    wrong=width&(p0[:,:10]!=g[:,None])
    overlap=width.sum(1)
    bygroup={}
    for label,mask in [('all',np.ones(len(g),bool)),('cold_error',coldmiss),
                       ('error',r0>10),('warm',k),('cold',~k),('cold_middle',mid)]:
        bygroup[label]=dict(n=int(mask.sum()),matched=float(overlap[mask].mean()),
            wrong=float(wrong[mask].sum(1).mean()),wrong_recall=float(wrong[mask].sum()/(p0[mask,:10]!=g[mask,None]).sum()),
            same_miss=int(((r[mask]>10)&(r0[mask]>10)).sum()),bins=bins(r[mask]))
        def first(x):
            return x[np.arange(len(x)),(x!=g[:,None]).argmax(1)][mask]
        bygroup[label]['first_wrong']=float((first(p)==first(p0)).mean())
    # Literal scores were sorted within fixed roles. Compare to the least competitive
    # selected member of the gold role. A role with no seat has no finite cutoff.
    def gap(pp,ss):
        same=role(view,pp[:,:10])==k[:,None]
        cutoff=np.where(same,ss[:,:10],np.inf).min(1)
        gold=np.where(pp==g[:,None],ss,-np.inf).max(1)
        return cutoff-gold
    a,b=gap(p0,z0),gap(p,z)
    ok=mid&np.isfinite(a)&np.isfinite(b)
    paired=dict(n=int(ok.sum()),anchor=float(np.median(a[ok])),trial=float(np.median(b[ok])),
                mae=float(abs(a[ok]-b[ok]).mean()),mid_missing=int((mid&~ok).sum()))
    out=dict(groups=bygroup,mid_gap=paired,mid_both=int((mid&(r>20)&(r<=50)).sum()),
             pool_common=float(np.mean([len(np.intersect1d(i,j)) for i,j in zip(p0,p)])))
    return out,overlap,wrong.sum(1),coldmiss

def measure():
    g,f,tr,b,h=design()
    src=np.load(D/'panel.npz')
    rows,p,z,k,roleid=[src[key] for key in ('rows','p','s','k','role')]
    assert len(p)==2*(M-3840) and p.shape==k.shape==z.shape
    assert (np.diff(z,axis=1)<=0).all() and (np.diff(np.sort(p,1),axis=1)>0).all()
    assert np.all(roleid//2==b[rows]) and np.all(roleid!=h[rows])
    score=read()
    for view in VIEWS:
        cases=list(markets(view))
        for j,q,ref in cases:
            a=np.load(D/f'{view}{j}.npz')
            assert np.array_equal(a['q'],q) and np.array_equal(a['bank'],ref)
            if j<8:
                assert not np.isin(q,cases[j^1][2]).any()
                assert not np.isin(q,np.load(OLD/f'base{j//2}.npz')['train']).any()
                assert not np.isin(q,cases[j^1][1]).any()
    prior=np.load(OLD/'gallery.npz')['p']
    oldq,oldp,_,_,oldz,order=controls()
    oldp,oldz=[np.take_along_axis(x,order,1) for x in (oldp,oldz)]
    out={'panel':sha(D/'panel.npz'),'protocol':'same dev, frozen. No 4k. Not a v649 comparison.'}
    parts={}
    for view,ix,sub in zip(VIEWS,np.split(np.arange(len(p)),2),np.split(np.arange(1600),2)):
        lev=f[rows[ix]]
        train=ix[lev<3];reserve=ix[lev==3];dev=ix[lev==4]
        parts['reserve_'+view]=reserve;parts['dev_'+view]=dev
        assert np.array_equal(oldq[sub],rows[dev]) and np.array_equal(role(view,p[dev]),k[dev])
        target=g[rows[dev]]
        s=score[rows[dev]]
        i=(-s).argsort(1,kind='stable')
        wp=np.take_along_axis(prior[rows[dev]],i,1)
        ws=np.take_along_axis(s,i,1)
        weak,l0,w0,cm=align(view,target,oldp[sub],oldz[sub],wp,ws)
        new,l1,w1,_=align(view,target,oldp[sub],oldz[sub],p[dev],z[dev])
        def difference(delta):return (np.asarray(ci(delta))/len(delta)).tolist()
        comp=dict(top10_mean_ci=difference(l1-l0),wrong_mean_ci=difference(w1-w0),
                 coldmiss_ci=difference((l1-l0)[cm]))
        a=dict(weak=weak,reconstruction=new,overlap_lift=comp)
        for key,j in [('train',train),('reserve',reserve),('dev',dev)]:
            a[key]=profile(g[rows[j]],p[j],z[j],k[j])
        a['old']=profile(target,oldp[sub],oldz[sub],role(view,oldp[sub]))
        a['cold_only']=profile(target,wp,ws,role(view,wp))
        # No selection against outcome labels of the old pipeline. A stronger challenge
        # must match more actual rivals in both views before training the reader.
        a['gate']=bool(min(comp['top10_mean_ci'])>0 and min(comp['wrong_mean_ci'])>0 and
                       l1[cm].mean()>l0[cm].mean() and a['dev']['r300']>=a['cold_only']['r300'])
        out[view]=a
        print(view,'r10',*[round(a[n]['r10'],5) for n in ('train','reserve','dev','old')],'r300',a['dev']['r300'])
        print('overlap',l0.mean(),l1.mean(),'cold error',l0[cm].mean(),l1[cm].mean(),
              'mid',weak['mid_both'],new['mid_both'],'advance',a['gate'])
    out['advance']=all(out[v]['gate'] for v in VIEWS)
    (D/'matching.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    order=(-score[rows]).argsort(1,kind='stable')
    first=np.take_along_axis(prior[rows],order,1)
    rr=np.stack([rank(g[rows],x) for x in (first,p)])
    tt=np.stack([first[:,:10],p[:,:10]])
    arena_eval.ledger.D=D
    arena_eval.CMD=CMD
    # Use the existing ledger with a directory local to this study.
    import subprocess
    arena_eval.ledger.register('strong_oof',CMD,subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
       ['no_bank','mixed'],rows,rr,tt,parts,[0,0],float(src['secs'])+sum(float(np.load(d)['secs']) for v in VIEWS
                  for j in range(10) for d in (D/f'{v}{j}.npz',D/f'full_{v}{j}.npz')))

if __name__=='__main__':
    with threadpool_limits(3):measure()

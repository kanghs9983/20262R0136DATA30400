"""Recover the standalone and competitive probabilities with frozen parameters.
Replay both arms on local panels before generating official scores."""
import time,numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from official_401_terms import OUT
from release_clock import DIR,DEST as OLD,load,stack,EX
from transport_evidence import clocks
from template_calendar import basis,OUT as CLOCK,G,N,DEV
from density_validation import D,E
from consent_fusion import DEST,TERM
from conditional_era import store_offset
from outside_pressure import clear
from v379_benchmark import LOCAL,VIEWS

def data():
    a=np.load(CLOCK/'density.npz')
    b=np.load(CLOCK/'honest.npz')
    return dict(ref=a['ref'],doc=b['item'],bias=b['norm'],
        w371=np.load(E/'v371_rank.npz')['w'][DEV],
        w388=np.load(CLOCK/'calibrated_oof.npz')['w'][DEV],
        w390=np.load(TERM/'calibration.npz')['weights'][DEV],
        w392=np.load(DEST/'coefficients.npz')['w'],theta=np.load(E/'conditional.npz')['theta'],
        era=np.load(D/'era.npz')['ll'],lex=np.load(E/'residual.npz')['ll'],
        cal=np.load(DEST/'protect.npz')['w'])

def process(par,query,bucket,seen,p,s,wide,on,gap,terms):
    def time_score(items):
        return np.einsum('ijk,ik->ij',par['doc'][items],query)-par['bias'][items]
    aa,bb=clocks(par['era'],par['lex'],bucket,wide)
    base=on+aa*par['w371'][0]+bb*par['w371'][1]
    left=base+time_score(wide)*par['w388']
    right=base+np.einsum('ijk,k->ij',terms[:,300:],par['w390'])
    prob=[];top=[]
    for raw,c in zip([left,right],par['cal']):
        prob.append(softmax(np.column_stack([raw*c[0],np.full(len(p),c[1])]),1)[:,:-1])
        top.append(np.take_along_axis(wide,np.argsort(-raw,1,kind='stable')[:,:10],1))
    a,b=clocks(par['era'],par['lex'],bucket,p)
    # The original v375 estimator quantized the third feature at this step.
    offset=store_offset(p,wide,gap)
    e=np.stack([a,b,offset],2)*(~seen[p])[:,:,None]
    x=np.dstack([terms[:,:300],time_score(p)])
    x=np.concatenate([x*flag[:,:,None] for flag in [~seen[p],seen[p]]],2).astype('f')
    w=par['w392']
    extra=x[:,:,:2]@w[:2]+x[:,:,3:5]@w[3:5]
    tick=x[:,:,2]*w[2]+x[:,:,5]*w[5]
    return dict(prob=np.stack(prob),top=np.stack(top),score=s+e@par['theta']+extra+tick)

def verify(par):
    ref=np.load(DEST/'protect.npz')
    on=np.load(D/'store_pair.npz')
    hist=np.load(CLOCK/'density.npz')['query'][N+DEV:]
    buckets=np.load(D/'era.npz')['bucket'][:,N+DEV:]
    g=np.load(TERM/'slate.npz')['x'][DEV:]
    for v in VIEWS:
        s=np.load(EX/f'utility_{v}.npz')['held']
        z=np.load(DEST/f'pressure_{v}.npz')
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        extra=np.load(DEST/f'{v}_False.npz')['x']
        term=extra[:,:,:2]+extra[:,:,3:5]
        for i in range(0,len(hist),384):
            sl=slice(i,i+384)
            out=process(par,hist[sl],buckets[:,sl],k,z['p'][sl],s[sl],ref['p'][sl],
                  on['on'][DEV:][sl],(on['on'][DEV:][sl]-on['off'][DEV:][sl]),np.concatenate([term[sl],g[sl]],1))
            assert np.array_equal(out['top'],ref['top'][:,sl])
            np.testing.assert_allclose(out['prob'],ref['prob'][:,sl],atol=1.e-7)
            np.testing.assert_allclose(out['score'],z['score'][sl],atol=2.e-7)
        print('paired panels',v,len(hist),flush=True)

def run():
    path=OUT/'panels.npz'
    if path.exists():return
    t=time.perf_counter()
    par=data()
    verify(par)
    mem=np.load(DIR/'memory.npz')
    ids=mem['qids']
    q=basis(mem['m'][mem['query'],:,0],par['ref'])
    assert np.array_equal(basis(mem['m'][:len(G),:,0],par['ref']),np.load(CLOCK/'density.npz')['query'])
    buckets=np.load(OLD/'events.npz')['bucket']
    known=mem['inv']>=0
    base=load(OLD/'market.npz',ids)
    z=load(OUT/'terms.npz',ids)
    hist=stack(OUT/'time',384,ids)
    assert np.array_equal(base['p'],z['p'][:,:300])
    assert np.array_equal(hist['p'],z['p'][:,300:])
    groups=[]
    for i in range(0,len(ids),384):
        sl=slice(i,i+384)
        groups.append(process(par,q[sl],buckets[:,sl],known,base['p'][sl],base['s'][sl],
             hist['p'][sl],hist['on'][sl],hist['gap'][sl],z['x'][sl]))
    raw=np.vstack([a['score'] for a in groups])
    top,prob=[np.concatenate([a[k] for a in groups],1) for k in ('top','prob')]
    price,total=clear(base['p'],raw,np.load(DEST/'market_params.npz')['w'])
    assert all(np.isfinite(val).all() for val in [raw,price,prob])
    np.savez(path,qids=ids,query=q,p=base['p'],wide=hist['p'],top=top,prob=prob,score=raw,price=price)
    print('official panels',len(ids),round(time.perf_counter()-t,1),flush=True)
if __name__=='__main__':
    with threadpool_limits(3):run()

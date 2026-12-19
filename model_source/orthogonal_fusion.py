"""Join two disjoint exchange policies and test two-way preservation using a novel learned witness."""
import time
import numpy as np
from fusion_benchmark import DIR,VEC,FRAG,LOCAL,ROOT,baseline,VIEWS,prior,log
from audit_slate import calibrate,carry
from audit_abstention import route
from paired_market import gather
from local_postings import N,DEV

def components():
    a=baseline()
    warm={}
    cat=np.load(FRAG/'dual.npz')
    z=np.load(DIR/'neural_bank.npz')
    bank=np.load(VEC/'grounded.npz')
    for v in VIEWS:
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        warm[v],_=route(a[v],known,prior(v,a['qids']),cat[v],cat[v+'_score'],bank,z,v)
    p=np.load(DIR/'panel.npz')['pool'][N:]
    x,y=[np.load(DIR/f'{key}.npz')['score'] for key in ['control','late']]
    w,_=calibrate(x,y,p)
    return a,warm,p[DEV:],(y-x)[DEV:]*w[1]

def join(a,warm,cold):
    out={}
    for v in VIEWS:
        old=a[v]
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        m=warm[v]!=old
        n=cold[v]!=old
        assert not (m&n).any() and known[old[m]].all() and known[warm[v][m]].all()
        assert not known[old[n]].any() and not known[cold[v][n]].any()
        out[v]=np.where(m,warm[v],cold[v])
        assert np.array_equal(out[v][:,:5],old[:,:5])
    return out

def stable_core(a,p,extra):
    from conditional_replay import replay
    from audit_stable_core import retain
    split=np.load(ROOT/'v235_cold_expansion/conditional.npz')
    span=np.load(ROOT/'v251_conditional_blocks/neural.npz')
    dense=np.load(VEC/'vectors4.npz')['rank'][DEV:]
    out={}
    for v in VIEWS:
        c=dict(np.load(ROOT/f'v240_cold_capacity/{v}.npz'))
        assert np.array_equal(c['qids'],a['qids']) and np.array_equal(c['qids'],split['qids'])
        # Optional per-view measurements must not share the other view's nominations.
        pool,signal=(p[v],extra[v]) if isinstance(p,dict) else (p,extra)
        changes=gather(c['items'],pool,signal)
        direct=a[v].copy();alt=direct.copy()
        for k in range(4):
            sel=split['fold']==k
            part={key:val[sel] for key,val in c.items()}
            w=np.load(ROOT/f'v241_cold_uncertainty/fold{k}.npz')
            params=[w[n] for n in ('mu','sd','beta','cov')]
            adjust=span[v][sel]+np.nan_to_num(changes[sel])
            direct[sel]=replay(part,params,adjust)
            eq=part['items'][:,:,None]==dense[sel,None,:]
            found=eq.any(2)
            part['x'][:,:,13]=-np.log1p(np.where(found,eq.argmax(2),300))
            part['x'][:,:,14]=found
            alt[sel]=replay(part,params,adjust)
        fixed=a[v]
        known=np.load(LOCAL/'witness.npz')[v+'_reference']
        # A previous reference edit may have occupied a cold slot. Preserve these
        # rows instead of replaying a cold slate across the reference budget.
        ok=np.array_equal(c['anchor'][:,:5],fixed[:,:5])
        assert ok
        mask=(known[fixed]|known[direct]|known[alt])
        lock=((direct!=fixed)&mask).any(1)|((alt!=fixed)&mask).any(1)
        y,_=retain(fixed,direct,alt)
        # Every changed member must have an observed score. Never treat absence as zero.
        def all_measured(x,y):
            moved=~(x[:,:,None]==y[:,None,:]).any(2)
            seen=(x[:,:,None]==pool[:,None,:]).any(2)
            return (~moved|seen).all(1)
        valid=~lock&all_measured(y,fixed)&all_measured(fixed,y)
        out[v]=np.where(valid[:,None],y,fixed)
    return out

def run():
    t=time.perf_counter()
    a,warm,p,delta=components()
    cold=carry(a,p,delta)
    combo=join(a,warm,cold)
    cmd='python orthogonal_fusion.py'
    log('v292_disjoint',combo,cmd,'locked v287 reference plus v290 cold, separate slots',dict(seconds=time.perf_counter()-t))
    t=time.perf_counter()
    guarded=stable_core(a,p,delta)
    log('v293_stable',join(a,warm,guarded),cmd,'cold residual at both original decisions, stable members only plus v287',dict(seconds=time.perf_counter()-t))

if __name__=='__main__':run()

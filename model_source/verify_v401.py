"""Test the same decision adapter on every historical Main and Alternate row."""
import json,numpy as np
from threadpoolctl import threadpool_limits
from verify_clock_release import run_batch,replay,N,DEV,VIEWS
from v379_benchmark import OUT as LEDGER,champion
from template_calendar import OUT as CLOCK
from official_401_terms import OUT
from paired_reserve import prepare,vote
from reserve_disagreement import guard

KEY='v401_overlap'

def params():
    a=np.load(CLOCK/'density.npz')
    t=np.load(CLOCK/'tempered.npz')
    return a['item'],float(t['temperature']),t['norm']

def tempered(args,query,model):
    p=args[10]['pool']
    d,beta,bias=model
    inc=np.einsum('ijk,ik->ij',d[p],query)*beta-bias[p]
    shifts=dict(args[12])
    shifts['complete']=shifts['complete']+inc
    return run_batch(*args[:12],shifts,*args[13:])['v379_early']

def apply(cold,v,heads,experts,bank=None,market=None):
    warm,_=vote(cold,heads,v,experts,False,bank=bank,market=market)
    final,_=guard(v,cold,warm,heads,experts,market=market)
    return warm,final

def run():
    model=params()
    query=np.load(CLOCK/'density.npz')['query'][N+DEV:]
    _,gold,a,_=champion()
    experts=prepare()
    result={}
    for n,v in enumerate(VIEWS):
        cold=np.full_like(a[v],-1)
        from fusion_benchmark import prior
        ids=np.load(LEDGER.parent/'v257_local_index/layout.npz')['qids'][N+DEV:]
        def capture(j,args):
            cold[j]=tempered(args,query[j],model)
        replay(v,n,capture)
        warm,final=apply(cold,v,prior(v,ids),experts)
        for name,actual in zip(['v399_tempered','v400_joint',KEY],[cold,warm,final]):
            ref=np.load(LEDGER/(name+'.npz'))[v]
            assert np.array_equal(ref,actual),(name,v,int((actual!=ref).any(1).sum()))
        result[v]={KEY:int((gold[:,None]==final).any(1).sum())}
        print(v,result[v],flush=True)
    (OUT/'verified.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    with threadpool_limits(3):run()

"""Lock a reader on internal products; no threshold search, historical training or submission."""
import json,time,subprocess
import torch
import numpy as np
from bridge_fit import D,BASE,VIEWS,design,load,infer,save,Evidence,ARMS,W,sha,threadpool_limits
from strong_match import rank,align
from arena_eval import ci,metric,ledger
from arena_transfer import controls

REPLAY='python bridge_embed.py && python bridge_fields.py && python bridge_fit.py && python bridge_eval.py'
def assess(tag,items,scores,names,seconds,peak,cmd=REPLAY):
    rows,p,k,s=items
    n=len(rows)//2
    assert np.array_equal(rows[:n],rows[n:])
    g=design()[0][rows]
    hits=p==g[:,None]
    status=np.where(hits.any(1),(hits&k).any(1).astype(int),-1)
    out=[]; detail={}
    for a in scores:
        w=a.shape[1]
        assert np.isfinite(a).all()
        ix=np.argsort(-a,axis=1,kind='stable')
        z=np.c_[np.take_along_axis(p[:,:w],ix,1),p[:,w:]]
        out.append(z)
    assert np.array_equal(out[0],p)
    r=np.stack([rank(g,z) for z in out])
    t=np.stack([z[:,:10] for z in out])
    groups={}
    for v,sub in zip(VIEWS,np.split(np.arange(len(rows)),2)):
        groups[tag+'_'+v]=sub
        detail[v]=dict(zip(names,metric(r,t,0,sub,status)))
        for i,name in enumerate(names):
            m=detail[v][name]
            m['r300']=float((r[i,sub]<=300).mean())
            z=(r[0,sub]>20)&(r[0,sub]<=50)&(status[sub]==0)
            m['cold21_50']=[int(z.sum()),int(((r[i,sub]<=10)&z).sum())]
            assert np.array_equal(r[i,sub]<=300,r[0,sub]<=300)
            print(v,name,round(m['r10'],5),m['new'],m['lost'],m['net'],m['net_cold_warm_absent'][:2],m['cold21_50'])
    u=(r<=10).astype('i')
    detail['intervals']={a:{b:ci((u[i]-u[j]).reshape(2,n).mean(0)) for j,b in enumerate(names[:i])}
                         for i,a in enumerate(names)}
    detail['artifact']=sha(BASE/'panel.npz')
    detail['commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    ledger.D=D
    ledger.register(tag,cmd,detail['commit'],names,rows,r,t,groups,[0]*len(names),seconds,peak)
    if not (D/f'{tag}.npz').exists():save(D/f'{tag}.npz',rows=rows,r=r,top=t,names=names)
    return detail,out

def decide():
    file=D/'reserve.json'
    if file.exists():return json.loads(file.read_bytes())
    items,_=load([8])
    scores=[items[-1][:,:W]]
    sec=peak=0.
    for arm in ARMS:
        z=np.load(D/f'{arm}.npz')
        assert z['model']==sha(D/f'{arm}.pt')
        assert np.array_equal(z['ev'],items[0]) and not np.isin(z['fit'],z['ev']).any()
        scores.append(z['score'])
        sec+=float(z['seconds']+z['infer'])
        peak=max(peak,float(z['peak']))
    d,_=assess('bridge_reserve',items,scores,['strong',*ARMS],sec,peak)
    # Frozen selection order. Require positive net in each environment and a
    # positive lower paired interval vs BOTH the panel and blinded correction.
    def quality(a):
        return (min(d[v][a]['net'] for v in VIEWS),-sum(d[v][a]['lost'] for v in VIEWS))
    eligible=[a for a in ARMS[1:] if quality(a)[0]>0 and
              min(d['intervals'][a][b][0] for b in ('strong','blind'))>0]
    d['promote']=max(eligible,key=quality) if eligible else None
    print('eligibility',d['promote'],d['intervals']['paired'])
    file.write_text(json.dumps(d,indent=2),encoding='utf8')
    return d

def transfer(d):
    arm=d['promote']
    if not arm or (D/'stress.json').exists():return
    from bridge_fields import run
    run(dev=True)
    items,obs=load([9])
    net=Evidence().cuda()
    net.load_state_dict(torch.load(D/f'{arm}.pt',weights_only=True))
    t=time.perf_counter()
    a=infer(net,obs,False)
    z,out=assess('bridge_dev',items,[items[-1][:,:W],a],['strong',arm],time.perf_counter()-t,
                 torch.cuda.max_memory_allocated()/2**20)
    # This older route is for measuring agreement only, never supplied to net.
    q,p0,_,_,s0,order=controls()
    assert np.array_equal(q,items[0])
    u,v=[np.take_along_axis(x,order,1) for x in (p0,s0)]
    # Tail positions survive unchanged, but their logits are not comparable.
    new=np.c_[np.sort(a,axis=1)[:,::-1],np.full_like(items[-1][:,W:],-np.inf)]
    for view,ii in zip(VIEWS,np.split(np.arange(len(q)),2)):
        z[view]['agreement']=align(view,design()[0][q[ii]],u[ii],v[ii],out[-1][ii],new[ii])[0]
        print(view,'agreement',z[view]['agreement']['groups']['all']['matched'],z[view]['agreement']['mid_both'])
    (D/'stress.json').write_text(json.dumps(z,indent=2),encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(3):transfer(decide())

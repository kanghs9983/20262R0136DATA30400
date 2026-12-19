"""Replay the frozen chain on both historical slates and on the test cohort.
No label or split indicator enters the decision functions. No remote access.
"""
import sys,json,time
from filelock import FileLock
from pathlib import Path
import numpy as np
from scipy.special import softmax,logsumexp
from threadpoolctl import threadpool_limits
from official_571_positions import T,OLD,save
from export_v522 import anchor,posterior,load,read_anchors,sha,export
from v522_benchmark import VIEWS,ROOT,OUT,DEV,LOCAL,champion
from joint_readout import gather,design,patch
from outside_pressure import clear
from stateful_odds import certify
from retrieval_ratio import BASE,decide
from joint_ballot import join
from warm_likelihood import assign
from two_way_choice import bid
from reference_referee import referee
from reference_assignment import within
from prefix_challenge import measured,choose
from prefix_referee import early,offer,reconcile
from slate_likelihood import fit,lookup as find
from choice_fusion import lookup
KEY='v571_compatible'
J=ROOT/'v553_joint'
H=ROOT/'v558_identity'
U=ROOT/'v529_views'

def masses(heads,p,post):
    a,l,r=heads
    alpha=np.sqrt(np.where(a>=0,l,0.).astype('d')*np.where(a>=0,r,0.).astype('d'))
    alpha/=alpha.sum(1,keepdims=True)
    u=np.sort(np.column_stack([a,p]),axis=1)
    repeat=np.column_stack([np.zeros(len(a),bool),np.diff(u,axis=1)==0])
    u[repeat|(u<0)]=50000
    u.sort(axis=1)
    u=u[:,:(u!=50000).sum(1).max()]
    x,y=np.zeros_like(u,dtype='d'),np.zeros_like(u,dtype='d')
    beta=softmax(post,1)
    for i in range(len(a)):
        valid=a[i]>=0
        x[i,np.searchsorted(u[i],a[i,valid])]=alpha[i,valid]
        y[i,np.searchsorted(u[i],p[i])]=beta[i]
    # v555 consumed the stored float32 archive, not an unrounded substitute.
    x=x.astype('f').astype('d')
    assert np.allclose(x.sum(1),1) and np.allclose(y.sum(1),1)
    return dict(u=u,x=x,y=y,z=fit(x,y))

def evidence(p,base,idx,x,metric,logit,k,buyer=None,*,before_price=False):
    w=np.load(OUT/'v485_joint_market_main.npz')['w']
    def price(s):
        cost,_=clear(p,s,w)
        return s*w[0]-w[1]-cost
    inc=(x@np.load(U/'choice.npz')['v530_catalog'][-1]).astype('d')
    inc-=x[:,:,BASE]@np.load(ROOT/'v542_ratio/control.npz')['beta']
    new=base+inc
    new+=logsumexp(base,1,keepdims=True)-logsumexp(new,1,keepdims=True)
    simple=price(new)
    head=gather(p,idx)
    avg=np.full(50000,np.nan)
    for j in range(4):
        docs=np.load(ROOT/f'v527_large/metric{j}.npz')['docs']
        avg[docs]=np.load(ROOT/f'v548_exposure/part{j}.npz')['avg']
    dist=25*(metric-.5*avg[head])
    f=np.load(ROOT/'v548_exposure/fits.npz')
    fe=design(gather(base,idx),logit,dist,gather(x,idx),f['avg'][head],f['beta'][-1])
    coef=np.load(J/'dev.npz')['beta'][-1]
    score=patch(base,fe,k[head],coef,idx)
    if buyer is not None:
        from inventory_transfer import repair
        assert buyer.shape==p.shape and (buyer[k[p]]==0).all()
        score=repair(score,buyer,k[p])
    assert np.isfinite(score).all() and np.isfinite(simple).all()
    return simple,(score if before_price else price(score)),fe[:,:,2:]@coef[2:],logit*coef[1]

def block(a,old,k,f,p,s,delta,heads,head,raw,simple,post,direct,reader):
    def guard(z):
        step=z-s
        y=decide(a,heads,p,step,z)
        return certify(a,old,y,k,f,p,delta,delta+step,z)
    left=guard(simple)
    right=guard(post)
    b,_=join(a,left,right)
    q=masses(heads,p,post)
    same,_=assign(np.where(k[a],a,b),k,q)
    obs=[lookup(head,heads[0],u) for u in heads[1:]]+[find(head,q['u'],q['y'])]
    cross,_=bid(b,b!=a,k,head,[np.log(np.where(t>0,t,np.nan)) for t in obs])
    scale,bias=np.load(H/'v559_identity.npz')['beta']
    verified,_=referee(a,b,same,cross,k,q,p,raw*scale+bias)
    core=within(b,verified,k)
    items,value=measured(head,direct,reader,core,a,k,q,lookup(head,p,raw)*scale+bias)
    full=choose(core,items,value,0)
    one=early(core,full)
    two=offer(core,k,q,p,raw)
    final=reconcile(core,one,two)
    assert np.array_equal(k[final],k[core]) and np.array_equal(core[:,5:],final[:,5:])
    assert (np.diff(np.sort(final,1),1)>0).all()
    return dict(v545_certificate=left,v554_slate=right,v555_ballot=b,v556_allocation=same,
        v557_reciprocal=cross,v561_referee=verified,v562_restricted=core,v568_prefix=full,
        v569_prefix_only=one,v570_early_reference=two,v571_compatible=final)

def infer(a,old,k,f,p,s,delta,heads,idx,raw,base,x,metric,logit,*,buyer=None):
    assert np.array_equal(f['anchor'],old) and p.shape==raw.shape==base.shape
    assert idx.min()>=0 and idx.max()<p.shape[1] and (np.diff(np.sort(idx,1),1)>0).all()
    assert logit.shape==metric.shape==idx.shape==(len(p),25)
    assert x.shape==(*p.shape,13)
    # Price across the entire cohort before any per-query batching.
    z=evidence(p,base,idx,x,metric,logit,k,buyer)
    items=gather(p,idx)
    result={}
    for i in range(0,len(a),384):
        sl=slice(i,i+384)
        d=block(a[sl],old[sl],k,{j:f[j][sl] for j in ('p','i','ok','low')},p[sl],
                s[sl],delta[sl],tuple(h[sl] for h in heads),items[sl],raw[sl],*(t[sl] for t in z))
        for key,arr in d.items():result.setdefault(key,[]).append(arr)
    return {key:np.vstack(y) for key,y in result.items()}

def verify(*,inventory=None):
    from full_shift import shifts
    from fusion_benchmark import prior
    from conditional_frontier import snapshot
    from passage_increment import cached_logits
    ids,g,a,old=champion()
    z=np.load(J/'held.npz')
    logits=cached_logits(gather(z['p'],z['idx']))
    checked={}
    for i,v in enumerate(VIEWS):
        sl=slice(i*4000,(i+1)*4000)
        p,s,_,(_,_,d)=shifts(v)
        k=np.load(LOCAL/'witness.npz')[v+'_reference']
        f=snapshot(v)
        h=prior(v,ids)
        ref=np.load(H/f'held_{v}.npz')
        ch=np.load(U/f'channels_{v}.npz')
        dist=np.load(J/f'distance_False_{v}.npz')
        assert all(np.array_equal(p,x) for x in (z['p'][sl],ref['p'],ch['p'][DEV:]))
        assert np.array_equal(gather(p,z['idx'][sl]),dist['head'])
        if inventory is not None:assert np.array_equal(inventory['p'][sl],p)
        result=infer(a[v],old[v],k,f,p,s,d,h,z['idx'][sl],ref['logits'][:,:,1],
                     z['base'][sl],ch['x'][DEV:],dist['metric'],logits[sl],
                     buyer=None if inventory is None else inventory['x'][sl])
        name=KEY
        if inventory is not None:
            name='v586_buyer'
            result={'v545_certificate':result['v545_certificate'],name:result[KEY]}
        checked[v]={}
        for key,r in result.items():
            expected=np.load(OUT/(key+'.npz'))[v]
            assert np.array_equal(r,expected),(v,key,int((r!=expected).sum()))
            checked[v][key]=int((r==g[:,None]).any(1).sum())
        print(v,len(result),'stages identical',name,checked[v][name],flush=True)
    path=(T if inventory is None else ROOT/'v586_official')/'verified.json'
    if path.exists():assert json.loads(path.read_bytes())==checked
    else:path.write_text(json.dumps(checked,indent=2))
    return checked

def reader(ids,head):
    from semantic_pairs import SHA
    rows=[]
    for i in range(0,len(ids),128):
        sl=slice(i,i+128)
        z=load(T/f'reader/{i}.npz',ids[sl])
        assert np.array_equal(head[sl],z['p']) and str(z['sha'])==SHA
        rows.append(z['x'])
    return np.vstack(rows)

def ready(path,ahead):
    if not ahead:return
    deadline=time.monotonic()+3600
    if not path.exists():print('waiting for',path.name,flush=True)
    while not path.exists():
        if time.monotonic()>deadline:raise TimeoutError(path.name)
        time.sleep(2)

def test(checked,*,with_buyer=False,ahead=False):
    ids,cat,k,old,_=anchor()
    cfg=json.loads(Path('releases/v522_odds/submission_check.json').read_bytes())
    path=Path(cfg['submission'])
    assert sha(path)==cfg['sha256']['submission']=='5d251c090260efad282aa450660b771aeb2fd73a129f78f21dea5ec84bf7bc3a'
    a=read_anchors(path,ids,cat)
    assert np.array_equal(a,load(OLD/'predictions.npz',ids)['final'])
    pos=load(T/'positions.npz',ids)
    assert np.array_equal(pos['known'],k)
    p=pos['p']
    assert np.array_equal(pos['head'],gather(p,pos['idx']))
    ref=load(T/'verifier.npz',ids)
    z=load(ROOT/'v401_official/panels.npz',ids)
    o=load(OLD/'scores.npz',ids)
    assert all(np.array_equal(p,r['p']) for r in (ref,z,o))
    assert np.array_equal(z['score']+o['mean'],pos['base'])
    s,d=posterior(p,z['score'],z['price'],o['mean'])
    del z,o
    f=load(OLD/'frontier.npz',ids)
    h=load(OLD/'heads.npz',ids)
    heads=tuple(h[t] for t in ('items','x','y'))
    dest=T;name=KEY;buyer=None
    if with_buyer:
        dest=ROOT/'v586_official'
        name='v586_buyer'
        costs=load(dest/'competition.npz',ids)
        assert np.array_equal(costs['p'],p)
        buyer=costs['x']
        assert json.loads((OUT/(name+'.json')).read_bytes())['meets_threshold']
    ready(T/'evidence.npz',ahead)
    ev=load(T/'evidence.npz',ids)
    ready(T/f'reader/{((len(ids)-1)//128)*128}.npz',ahead)
    logits=reader(ids,pos['head'])
    print('checked all reader shards, computing final slates',flush=True)
    result=infer(a,old,k,f,p,s,d,heads,pos['idx'],ref['x'],pos['base'],ev['x'],ev['metric'],logits,buyer=buyer)
    y=result[KEY]
    file=dest/'predictions.npz'
    if with_buyer:
        ready(T/'predictions.npz',ahead)
        prior=load(T/'predictions.npz',ids)
        assert np.array_equal(prior['v545_certificate'],result['v545_certificate'])
        print('different slates from v571',int((np.sort(prior['final'],1)!=np.sort(y,1)).any(1).sum()),flush=True)
    if file.exists():assert np.array_equal(y,load(file,ids)['final'])
    elif with_buyer:save(file,qids=ids,final=y)
    else:save(file,qids=ids,final=y,**result)
    export(name,a,cfg,ids,cat,y,checked,ledger=OUT,compliance=
           'Frozen v522, verified E5 v1 large, local v458 and reference models. No E5 v2 or Qwen added. Local export only.')

def run():
    enabled='--buyer' in sys.argv
    bank=np.load(ROOT/'v583_inventory/transfer.npz') if enabled else None
    if '--verify' in sys.argv:
        verify(inventory=bank)
        return
    name='v586_buyer' if enabled else KEY
    with FileLock(str(T/(name+'.export.lock'))):
        receipt=Path('releases')/name/'submission_check.json'
        if receipt.exists():
            cfg=json.loads(receipt.read_bytes())
            assert cfg['version']==name and cfg['queries']==19858
            assert sha(Path(cfg['submission']))==cfg['sha256']['submission']
            print('release already verified',name,flush=True)
            return
        checked=verify(inventory=bank)
        test(checked,with_buyer=enabled,ahead='--ahead' in sys.argv)

if __name__=='__main__':
    with threadpool_limits(2):run()

"""Apply v633 and v649 to the full official cohort before slate restriction."""
import json,sys,time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from official_649_origin import ROOT,T,PREV,inputs,ready,save
from export_v571 import (anchor,OLD,OUT,KEY,load,posterior,reader,evidence,
                         gather,block,clear,read_anchors,sha)
from cold_neighborhood import correction
from conserve_reference_set import restrict

def raw(ids,p,k,pos):
    path=T/'before_price.npz'
    if not ready(path,ids,p):
        buyer=load(ROOT/'v586_official/competition.npz',ids)
        assert np.array_equal(buyer['p'],p)
        ev=load(PREV/'evidence.npz',ids)
        logits=reader(ids,pos['head'])
        simple,score,direct,part=evidence(p,pos['base'],pos['idx'],ev['x'],ev['metric'],
                                         logits,k,buyer['x'],before_price=True)
        save(path,qids=ids,p=p,simple=simple,score=score,direct=direct,part=part)
    return np.load(path)

def price(ids,p,score,tag):
    path=T/f'post_{tag}.npz'
    if not ready(path,ids,p):
        w=np.load(OUT/'v485_joint_market_main.npz')['w']
        cost,_=clear(p,score,w)
        post=score*w[0]-w[1]-cost
        assert np.isfinite(post).all()
        save(path,qids=ids,p=p,x=post)
    return np.load(path)['x']

def modify(ids,p,k,z):
    values=[]
    for name in ('drift','clock','regime','lexical'):
        path=T/(name+'.npz')
        assert ready(path,ids,p),name
        values.append(np.load(path)['x'])
    x=np.stack(values,2)
    assert np.isfinite(x).all()
    beta=np.load(ROOT/'v645_seats/v645_all_seats.npz')['beta'][-1]
    score=correction(z,np.where(k[:,:,None],0.,x)@beta,k,1.)
    assert np.array_equal(score[k],z[k])
    return score

def run(tag):
    assert tag in ('633','649')
    ids,p,k=inputs()
    if ready(T/f'final_{tag}.npz',ids,p):return
    t=time.perf_counter()
    q,cat,known,old,_=anchor()
    assert np.array_equal(q,ids) and np.array_equal(k,known)
    cfg=json.loads(Path('releases/v522_odds/submission_check.json').read_bytes())
    path=Path(cfg['submission'])
    assert sha(path)==cfg['sha256']['submission']=='5d251c090260efad282aa450660b771aeb2fd73a129f78f21dea5ec84bf7bc3a'
    a=read_anchors(path,ids,cat)
    assert np.array_equal(a,load(OLD/'predictions.npz',ids)['final'])
    pos=load(PREV/'positions.npz',ids)
    head=pos['head']
    assert np.array_equal(head,gather(p,pos['idx']))
    ref=load(PREV/'verifier.npz',ids)
    z=load(ROOT/'v401_official/panels.npz',ids)
    o=load(OLD/'scores.npz',ids)
    assert all(np.array_equal(p,r['p']) for r in (ref,z,o))
    assert np.array_equal(z['score']+o['mean'],pos['base'])
    s,d=posterior(p,z['score'],z['price'],o['mean'])
    del z,o
    frontier=load(OLD/'frontier.npz',ids)
    assert np.array_equal(frontier['anchor'],old)
    f={j:frontier[j] for j in ('p','i','ok','low')}
    h=load(OLD/'heads.npz',ids)
    heads=tuple(h[j] for j in ('items','x','y'))
    data=raw(ids,p,k,pos)
    simple,base,direct,part=(data[j] for j in ('simple','score','direct','part'))
    assert ready(T/'origin.npz',ids,p)
    score=base+np.load(T/'origin.npz')['x']
    if tag=='649':score=modify(ids,p,k[p],score)
    verify=load(PREV/'predictions.npz',ids)['v545_certificate']
    logit=ref['x']
    def one(sl,post):
        return block(a[sl],old[sl],k,{j:v[sl] for j,v in f.items()},p[sl],s[sl],d[sl],
                     tuple(x[sl] for x in heads),head[sl],logit[sl],simple[sl],post[sl],direct[sl],part[sl])
    if tag=='633':
        sl=slice(0,384)
        replay=one(sl,price(ids,p,base,'586'))[KEY]
        assert np.array_equal(replay,load(ROOT/'v586_official/predictions.npz',ids)['final'][sl])
        print('v586 replay OK',len(replay),flush=True)
    post=price(ids,p,score,tag)
    print('priced',tag,round(time.perf_counter()-t,1),flush=True)
    dest=T/tag
    dest.mkdir(exist_ok=True)
    result=[]
    for i in range(0,len(ids),384):
        sl=slice(i,i+384)
        path=dest/f'{i}.npz'
        if not ready(path,ids[sl],p[sl]):
            b=one(sl,post)
            assert np.array_equal(b['v545_certificate'],verify[sl])
            save(path,qids=ids[sl],p=p[sl],y=b[KEY])
        result.append(np.load(path)['y'])
        if i%3840==0:print(tag,i,round(time.perf_counter()-t,1),flush=True)
    save(T/f'final_{tag}.npz',qids=ids,p=p,y=np.vstack(result))
    print(tag,'finished',round(time.perf_counter()-t,1),flush=True)

def combine():
    ids,p,k=inputs()
    values=[]
    for tag in ('633','649'):
        path=T/f'final_{tag}.npz'
        assert ready(path,ids,p)
        values.append(np.load(path)['y'])
    a,b=values
    y,info=restrict(a,b,k)
    assert np.array_equal(y[k[a]],a[k[a]]) and np.array_equal(k[y],k[a])
    assert np.array_equal(np.sort(restrict(a,b[:,::-1],k)[0],1),np.sort(y,1))
    path=T/'predictions.npz'
    if ready(path,ids,p):assert np.array_equal(np.load(path)['final'],y)
    else:save(path,qids=ids,p=p,origin=a,proposed=b,final=y)
    print('restriction',info,flush=True)
    return y

if __name__=='__main__':
    with threadpool_limits(2):
        for tag in sys.argv[1:] or ['633','649']:run(tag)
        if all((T/f'final_{tag}.npz').exists() for tag in ('633','649')):combine()

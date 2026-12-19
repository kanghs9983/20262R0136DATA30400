"""Train the frozen conditional architecture on new slates and assess the full path."""
import json,time,subprocess
import numpy as np
from link_gate import D as LINK,REPLAY
from bridge_cross import D as OLD,WIDTH,train,sha,design,threadpool_limits
from strong_match import rank
from arena_eval import metric,ci,ledger

def score(root):
    a=np.load(root/'slate_reserve.npz')
    pred=np.load(root/'cross_conditional.npz')
    assert pred['model']==sha(root/'cross_conditional.pt')
    q,p,k,s=[a[n] for n in ('q','p','k','prior')]
    assert np.array_equal(pred['ev'],q)
    g=design()[0]
    tr=np.load(root/'slate_train.npz')
    assert not np.intersect1d(g[tr['q']],g[q]).size
    assert np.array_equal(np.sort(pred['train']),np.flatnonzero(
        (tr['p'][:,:WIDTH]==g[tr['q'],None]).any(1)))
    idx=(-pred['score']).argsort(1,kind='stable')
    out=np.c_[np.take_along_axis(p[:,:WIDTH],idx,1),p[:,WIDTH:]]
    return q,p,k,out,pred

def run(root=LINK,key='link',cmd=REPLAY+' && python link_end.py'):
    path=root/'end.json'
    if path.exists():return json.loads(path.read_bytes())
    train(root,('conditional',))
    q,p,k,old,_=score(OLD)
    rows,t,flags,now,pred=score(root)
    g=design()[0][q]
    assert np.array_equal(rows,q)
    assert np.array_equal(np.sort(p,1),np.sort(t,1))
    assert np.array_equal(np.sort(p[:,:64],1),np.sort(t[:,:64],1))
    assert np.array_equal(np.sort(np.where(k,p,-1),1),np.sort(np.where(flags,t,-1),1))
    hits=p==g[:,None]
    status=np.where(hits.any(1),(k&hits).any(1).astype(int),-1)
    r=np.stack([rank(g,a) for a in [old,t,now]])
    lists=np.stack([x[:,:10] for x in [old,t,now]])
    original=np.load(OLD/'bridge_cross.npz')
    assert np.array_equal(original['r'][3],r[0]) and np.array_equal(original['top'][3],lists[0])
    parts=dict(zip(('main','alternate'),np.split(np.arange(len(q)),2)))
    d={}
    for v,ix in parts.items():
        m=metric(r,lists,0,ix,status)[2]
        z=ix[(r[0,ix]>20)&(r[0,ix]<=50)&(status[ix]==0)]
        m['mid_cold']=[len(z),int((r[2,z]<=10).sum())]
        d[v]=dict(final=m,cross_only=metric(r,lists,1,ix,status)[2])
        print(key,v,m['r10'],m['new'],m['lost'],m['net'],m['net_cold_warm_absent'],m['mid_cold'])
    delta=(r[2]<=10).astype(int)-(r[0]<=10)
    d['interval']=ci(delta.reshape(2,-1).mean(0))
    d['stress_gate']=bool(min(d[v]['final']['net'] for v in parts)>=20 and d['interval'][0]>0)
    print('paired',d['interval'],'stress gate',d['stress_gate'])
    ledger.D=root
    rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    ledger.register(key+'_end',cmd,rev,['prior_cross','before_cross','final'],q,r,lists,parts,[0,0,0],
                    float(pred['fit']+pred['infer']),float(pred['peak']))
    path.write_text(json.dumps(d,indent=2),encoding='utf8')
    return d

if __name__=='__main__':
    assert json.loads((LINK/'reserve.json').read_bytes())['advance']=='marks'
    with threadpool_limits(2):run()

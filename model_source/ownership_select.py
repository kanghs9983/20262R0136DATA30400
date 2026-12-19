"""Change memory counts only; all item preferences are frozen by C10."""
import sys,time
import numpy as np
import torch
from scipy.special import expit
from scipy.optimize import minimize
from ownership_packet import (D,JOIN,PUBLIC,BACK,FIXED,MAP,NEST,proof,sha,
                              design,folds,leaders,save,commit,threadpool_limits)
from ownership_t4 import integrate,brute
from marginal_panel import file,inputs
from donor_seats import model,prepare,decide,V
from donor_link import pack
from marginal_choice import place
from token_links import base,read
from tail_result import run

TAGS=['fixed','uncentered','null_adjusted']
CMD='python ownership_inner.py; python ownership_packet.py; T4 ownership_t4.py; python ownership_select.py'
OUT=D/'allocation_frozen.npz'
REPORT=D/'allocation_result.json'

def recover():
    m=dict(np.load(JOIN))
    r=np.load(BACK)
    assert m['proof'].tolist()==proof() and m['packet']==r['digest']==sha(PUBLIC)
    data=np.load(PUBLIC)
    sel=np.linspace(0,len(data)-1,56,dtype=int)
    v,c=torch.as_tensor(data[sel],dtype=torch.float64).unbind(2)
    cpu=integrate(v,c)
    torch.testing.assert_close(integrate(v[:4,:4],c[:4,:4]),brute(v[:4,:4],c[:4,:4]))
    np.testing.assert_allclose(cpu.numpy(),r['x'][sel],rtol=.00001,atol=.00001)
    assert np.array_equal(np.sort(m['restore']),np.arange(len(data)))
    print('null replay',sha(BACK)[:16],flush=True)
    return m,r['x'][m['restore']]

def innovations(before,shock,null):
    order=np.argsort(-before-shock,axis=1,kind='stable')
    after=np.take_along_axis(before+shock,order,1)
    z=np.stack([after-before,after-null[:,:,0]],1)
    # Source rank innovation and the marginal rank's own innovation.
    out=np.stack([z,np.broadcast_to(z[:,:,:1],z.shape),np.ones_like(z)],-1)
    return order,out

def fit(i,q,p,k,s,tabs,order,extra):
    g,_,tr,b,h=design()
    assert np.array_equal(np.sort(q),np.repeat(tr[b[tr]!=i],2))
    m=dict(np.load(model(i)))
    data=[]
    for v,r in zip(V,np.split(np.arange(len(q)),2)):
        _,warm,c,d,x,a=prepare(dict(q=q[r],p=p[r],k=k[r],s=s[r]),tabs[v])
        assert not np.isin(warm,g[tr[b[tr]==i]]).any()
        original=decide(m,d,x,a)[2]
        item=np.take_along_axis(warm,order[r],1)
        yes=item==g[q[r],None]
        no=c[:,::-1]==g[q[r],None]
        assert ((yes|no).sum(1)<=1).all()
        t,j=np.where(yes|no)
        data.append((q[r[t]],yes[t,j],original[t,j],extra[r[t],:,j]))
    rows,y,o,f=map(np.concatenate,zip(*data))
    assert np.array_equal(np.sort(m['q']),np.sort(rows))
    coeff=[]
    for z in f.transpose(1,0,2):
        def obj(w):
            new=o+z@w
            return np.logaddexp(0.,new).sum()-new@y+16*w@w,z.T@(expit(new)-y)+32*w
        res=minimize(obj,np.zeros(3),method='L-BFGS-B',jac=True,
                     bounds=[(0.,None),(None,None),(None,None)],options={'ftol':1.e-11})
        assert res.success
        coeff.append(res.x)
    print('fold',i,'pair events',len(rows),'weights',np.round(coeff,3).tolist(),flush=True)
    return np.stack(coeff)

def decide_counts(n,q,params,extra,order):
    _,_,tr,b,_=design()
    a=np.load(file(n))
    o=np.load(base.dest(n))
    z=np.load(FIXED)
    assert a['proof'].tolist()==inputs(n) and sha(base.dest(n))==read(base.REPORT)[n]['sha']
    assert np.array_equal(np.tile(tr,2),q) and np.array_equal(q,a['q']) and np.array_equal(q,z['q'])
    w=z[n+'_warm'][-1]
    np.testing.assert_array_equal(w,np.take_along_axis(a['w'],order,1))
    c=z[n+'_cold']
    odds=a['odds']
    logits=odds[:,None]+(params[b[q],:,None]*extra).sum(-1)
    assert np.isfinite(logits).all()
    # For nonmonotone odds the coherent solution maximizes total
    # conditional utility over all eleven possible allocations.
    price=2*expit(logits)-1.
    curve=np.concatenate([np.zeros((*price.shape[:2],1)),price.cumsum(2)],2)
    sizes=np.vstack([o['active'].sum(1),curve.argmax(2).T])
    pred=np.stack([place(w,c,o['active'],j) for j in sizes])
    np.testing.assert_array_equal(pred[0],z[n+'_pred'][-1])
    return pred,sizes,w,c

def freeze(verify):
    start=time.perf_counter()
    m,null=recover()
    a=np.load(MAP)
    tabs={v:pack(v) for v in V}
    idx=0;params=[];info={}
    for n,q,p,k,s in folds():
        assert np.array_equal(q,a[n+'_row'])
        end=idx+len(q)
        before=m[n+'_old']
        order,extra=innovations(before,m[n+'_shock'],null[idx:end])
        idx=end
        if n.isnumeric():
            warm=np.take_along_axis(s,leaders(p,k,s),1).astype('d')
            np.testing.assert_allclose(before,warm-warm[:,:1])
            params.append(fit(int(n),q,p,k,s,tabs,order,extra))
            trained=time.perf_counter()
        else:
            val=decide_counts(n,q,np.stack(params),extra,order)
            for key,arr in zip(('pred','count','warm','cold'),val):
                info[n+'_'+key]=arr
            info['q']=q
    assert len(null)==idx
    info.update(tags=TAGS,params=np.stack(params),packet=sha(PUBLIC),result=sha(BACK),inputs=sha(JOIN))
    if OUT.exists():
        stored=np.load(OUT)
        for k,x in info.items():np.testing.assert_array_equal(x,stored[k])
    else:
        assert not verify
        save(OUT,**info,commit=commit(),fit=trained-start+np.load(NEST)['train'].sum(),
            apply=time.perf_counter()-trained+float(np.load(NEST)['apply']))
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        verify='--verify' in sys.argv
        freeze(verify)
        run(verify,OUT=OUT,PACK=PUBLIC,GPU=BACK,MAP=JOIN,TAGS=TAGS,CMD=CMD,
            REPORT=REPORT,prefix='allocation_null_')

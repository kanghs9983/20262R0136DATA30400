"""Predeclared transport stress test on the frozen, stronger, paired development slates.
No training on this cohort. No 4k historical labels. Anchor priors substitute for OOF
priors at inference here only. This is NOT the identical-path primary test.
"""
import time,json
import torch
import numpy as np
from sklearn.preprocessing import normalize
from arena_input import D,L,R,N,M,K,SEED,save,sha,posting,matrix,field,threadpool_limits,vectors
from arena_clock import features
from arena_learn import WIDTH,Decision,NAMES
from identity_control import D as OLD,gather
from identity_decision import slate

def controls():
    path=OLD/'anchor.npz'
    assert sha(path)==json.loads((OLD/'sources.json').read_bytes())['frozen']['anchor']
    u=np.load(path)
    assert sha(OLD/'locked.npz')==json.loads((OLD/'decision.json').read_bytes())['sha']
    b=np.load(OLD/'locked.npz')
    p,k,rows=u['p'],u['k'],u['rows']
    assert np.array_equal(rows,np.tile(np.arange(N,M),2))
    assert np.array_equal(u['fold'][:800],u['fold'][800:])
    assert np.allclose(b['z'][0],u['s'][u['fold'],np.arange(len(p))])
    # Base order is literal cold ordering inside historically reserved positions.
    # Use common logit for warm, literal for cold, normalized to same mass by role.
    from scipy.special import logsumexp
    s=b['z'][0].copy()
    cold=b['z'][1]
    a=logsumexp(np.where(k,-np.inf,s),1,keepdims=True)
    c=logsumexp(np.where(k,-np.inf,cold),1,keepdims=True)
    z=np.where(k,s,cold+a-c)
    order=b['order'][1]
    assert np.array_equal(slate(p,k,s,z),order)
    return rows,p,k,s,z.astype('f'),order

def prepare():
    if (D/'transfer.npz').exists():return
    t=time.perf_counter()
    rows,p,k,s,z,order=controls()
    # Natural top 64 by the archived strong order, not by the new ranker.
    picks=order[:,:WIDTH]
    raw_z=np.load(L/'layout.npz')
    lex=matrix('q')[N:M].tocsr()
    wt=np.log(50001/(raw_z['df']+.5)).astype('f')*(1-.60*raw_z['meta'][:,0])
    lex.data[:]=np.sqrt(lex.data)*wt[lex.indices]
    table=(field('title')+.65*field('store')+.45*field('body')).T.tocsr()
    e=vectors('passage',50000)
    v=vectors('query',800)
    ec=normalize(e-e.mean(0))
    vc=normalize(v-e.mean(0))
    u=np.load(R/'v332_family/local.npz')
    a=u['vec'][N:M].astype('f')
    b=u['title'].astype('f');c=u['body'].astype('f')
    rev=matrix('rev')[N*5:M*5].astype(np.int64)
    q=sum(rev[j::5]*(1<<j) for j in range(5)).tocsr()
    ptr=matrix('ptr')
    ptr.data=(ptr.data//8)*32+1
    post=np.load(L/'post.npy',mmap_mode='r')
    plen=np.log1p(np.diff(ptr.indptr))
    clock=dict(np.load(D/'clock.npz'))
    features_x=[];features_r=[]
    for i in range(0,len(p),40):
        j=i%800
        panel=p[i:i+40]
        x,r=posting(q,ptr,post,plen,panel,j)
        pick=picks[i:i+40]
        def cut(x):return x[np.arange(len(panel))[:,None],pick]
        top=cut(panel)
        def sim(data):return data[top]@a[j:j+40].transpose(0,2,1)
        rr=np.concatenate([cut(r),sim(b)[...,None],sim(c)[...,None]],axis=3)
        raw=np.stack([np.take_along_axis((lex[j:j+40]@table).toarray(),top,1),
                      gather(v[j:j+40],e,top),gather(vc[j:j+40],ec,top)],axis=2)
        components=np.concatenate([raw,cut(x).astype('f2').astype('f'),features(rows[i:i+40],top,clock)],2)
        features_x.append(components)
        features_r.append(rr.astype('f2').astype('f'))
    save('transfer',x=np.vstack(features_x),r=np.vstack(features_r),seconds=time.perf_counter()-t)
    print('prepared strong test',round(time.perf_counter()-t,1))

def run():
    if (D/'transport.npz').exists():return
    t=time.perf_counter()
    rows,p,k,s,z,order=controls()
    sel=order[:,:WIDTH]
    prior=np.take_along_axis(z,sel,1)
    base=np.stack([prior,prior-prior[:,9:10],prior-prior[:,:1],
                   np.broadcast_to(prior[:,9:10],prior.shape)],2)
    a=np.load(D/'transfer.npz')
    scales=np.load(D/'scales.npz')
    def norm(key,x):return torch.from_numpy(((x-scales[key+'mu'])/scales[key+'sd']).clip(-7,7)).cuda()
    x=norm('x',np.concatenate([base,a['x']],2))
    r=norm('r',a['r'])
    b=torch.from_numpy(prior).cuda()
    orders=[order,(-z).argsort(1,kind='stable')]
    names=['literal','release']
    with torch.no_grad():
        for mode in NAMES[1:]:
            m=Decision(x.shape[2],r.shape[3],mode!='independent_set')
            m.load_state_dict(torch.load(D/f'{mode}.pt',map_location='cpu',weights_only=True))
            m.eval().cuda()
            rr=r
            if mode=='scrambled_set':
                gen=torch.Generator(device='cuda').manual_seed(SEED+81)
                ix=torch.rand(r.shape[:3],generator=gen,device='cuda').argsort(2)
                rr=torch.gather(r,2,ix[...,None].expand_as(r))
            out=torch.cat([m(x[i:i+128],rr[i:i+128],b[i:i+128]) for i in range(0,len(x),128)])
            trial=z.copy()
            trial[np.arange(len(p))[:,None],sel]=out.cpu().numpy()
            # Evaluate the whole list once, including potential loss of warm hits.
            orders.extend([slate(p,k,s,trial),(-trial).argsort(1,kind='stable')])
            names.extend([mode+'_fixed',mode+'_free'])
    save('transport',order=np.stack(orders),names=names,seconds=time.perf_counter()-t)

if __name__=='__main__':
    import sys
    with threadpool_limits(3):
        prepare()
        if '--prepare' not in sys.argv:run()

"""Query-local evidence. One catalog witness per review and six disjoint
reference edges. No linkage keys or right-side raw values reach a learner."""
import time
import numpy as np
import torch
from torch.nn.functional import normalize
from bridge_embed import D,R,N,read,save
from strong_bank import D as BASE,VIEWS,design,threadpool_limits,sha
from identity_control import vectors,verified
from local_history import SLOTS

def source(view,j,a):
    g,f,_,b,h=design()
    z=np.load(BASE/f'{view}{j}.npz')
    q=z['q']
    rows=a['rows']
    ix=np.flatnonzero((h[rows]==j)&(np.arange(len(rows))//(len(rows)//2)==VIEWS.index(view)))
    assert np.array_equal(rows[ix],q)
    p,k,s,role=[a[key][ix] for key in ('p','k','s','role')]
    assert (role//2==b[q]).all() and not (role==h[q]).any()
    if j<8:assert np.all(role==(j^1)) and not (h[z['bank']]==(j^1)).any()
    assert (z['bank']<(N if j<9 else len(g))).all()
    idx=np.full(50000,-1,'i')
    idx[g[z['bank']]]=z['bank']
    ref=idx[p]
    assert np.array_equal(ref>=0,k)
    # Align catalog cues by product key, including the 32 genuinely fresh proposals.
    src,valid=z['p'],z['valid']
    raw=np.load(BASE/f'full_{view}{j}.npz')['raw']
    aligned=np.zeros((*p.shape,3),'f')
    for i in range(0,len(q),64):
        sl=slice(i,i+64)
        take=np.arange(len(src[sl]))[:,None]
        at=np.full((len(take),50000),-1,'i2')
        # An unavailable extra slot can contain a duplicate product key.
        # Keep the original valid product's features when aligning scores.
        u,v=np.where(valid[sl])
        at[u,src[sl][u,v]]=v
        ii=at[take,p[sl]]
        assert (ii>=0).all() and valid[sl][take,ii].all()
        aligned[sl]=raw[sl][take,ii]
    return q,p,k,s,ref,idx[g[q]]>=0,aligned,a['cold'][ix]

@torch.inference_mode()
def fields(q,p,ref,view,doc,rv,meta,digest):
    left,right=SLOTS[view]
    assert not set(left)&set(right)
    # Score scale and review specificity measured against all 50k legal products.
    rr=[]
    for i in range(0,len(q),48):
        ids=q[i:i+48]
        item=torch.as_tensor(p[i:i+48],device='cuda',dtype=torch.long)
        sim=(rv[ids].flatten(0,1)@doc.T).float().reshape(len(ids),5,-1)
        mu=sim.mean(2,keepdim=True)
        sd=sim.std(2,keepdim=True).clamp_min(.01)
        top=sim.topk(100,dim=2).values
        a=sim.gather(2,item[:,None].expand(-1,5,-1))
        z=(a-mu)/sd
        x=torch.stack([z/4,(a-top[:,:,9:10])/sd,(a-top[:,:,-1:])/sd,
                 (top[:,:,:1]-top[:,:,9:10]).expand_as(a)/sd,
                 (top[:,:,9:10]-mu).expand_as(a)/sd/6],3)
        rr.append(x.transpose(1,2).half().cpu().numpy())
    edge=np.zeros((*p.shape,2,3,3),'f2')
    i,j=np.where(ref>=0)
    for a in range(0,len(i),4096):
        u,v=i[a:a+4096],j[a:a+4096]
        who,where=q[u],ref[u,v]
        assert not (digest[who][:,left,None]==digest[where][:,None,right]).any()
        l,r=rv[who][:,left].float(),rv[where][:,right].float()
        target=doc[p[u,v]].float()
        # Remove agreement explained by projecting both observations on the proposed product.
        def residual(y):
            return normalize(y-(y*target[:,None]).sum(2,keepdim=True)*target[:,None],dim=2)
        raw=l@r.transpose(1,2)
        rem=residual(l)@residual(r).transpose(1,2)
        edge[u,v,:,:,:2]=torch.stack((raw,rem),3).cpu().numpy()
        dist=abs(meta[who][:,left,0,None]-meta[where][:,None,right,0])
        edge[u,v,:,:,2]=(np.log1p(dist)-5)/2
    return np.vstack(rr),edge

def run(dev=False):
    verified()
    key=sha(BASE/'panel.npz')
    rv,sec,peak=read()
    if dev:
        rv=np.concatenate((rv,vectors('individual',4000).reshape(800,5,-1)))
    a=np.load(R/'v332_family/local.npz')
    meta,digest=a['meta'][:len(rv)],a['digest'][:len(rv)]
    def center(z):
        x=torch.as_tensor(z,device='cuda')
        return normalize(x-x.flatten(0,-2).mean(0),dim=-1).half()
    doc=center(vectors('passage',50000))
    # Use a frozen, donor-only origin. Neither held text nor another request changes the scale.
    mask=design()[1][:len(rv)]==0
    rv=normalize(torch.as_tensor(rv-rv[mask].mean((0,1)),device='cuda'),dim=2).half()
    panel=dict(np.load(BASE/'panel.npz'))
    for j in ([9] if dev else range(9)):
        for view in VIEWS:
            path=D/f'{view}{j}.npz'
            if path.exists():
                assert np.load(path)['panel']==key
                continue
            t=time.perf_counter()
            q,p,k,s,ref,warm,raw,cold=source(view,j,panel)
            reviews,edges=fields(q,p,ref,view,doc,rv,meta,digest)
            assert np.isfinite(reviews).all() and np.isfinite(edges).all()
            assert not edges[~k].any()
            save(path,q=q,p=p,k=k,s=s,cold=cold,raw=raw,review=reviews,edge=edges,panel=key,seconds=time.perf_counter()-t,
                 peak=torch.cuda.max_memory_allocated()/2**20)
        print('evidence',j,len(q),flush=True)

if __name__=='__main__':
    with threadpool_limits(3):run()

"""One catalog, two measured channels, five exchangeable buyers.
Learn per-axis conditional buyer distributions only on the donor set.
The grouping contrast preserves every buyer's link to the listing.
"""
import sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from frontier_market import ROOT,INDEX,source,design,sha,commit,save,threadpool_limits
from graph_inputs import CAT,origin
from bridge_embed import DIR,N,REV,read
from setwise_train import pace
D=ROOT/'random_effects'
D.mkdir(exist_ok=True)
FIT=D/'axes.npz'
OUT=D/'training.npz'
TAGS=['mean_cosine','iid','repeated']
def signature():
    return [sha(Path(__file__)),sha(INDEX),*origin(),*[sha(DIR/f'{i}.npz') for i in range(0,5*N,1024)]]

def world():
    g,f,tr,b,h=design()
    idx=np.flatnonzero(f==0)
    assert len(idx)==3840 and not np.intersect1d(g[idx],g[tr]).size
    assert np.isin(tr,np.flatnonzero((f==1)|(f==2))).all()
    cat=torch.from_numpy(np.load(CAT)).cuda().float()
    assert cat.shape==(50000,2,1024)
    a=torch.from_numpy(read()[0]).cuda()
    rev=normalize(a-a[idx].mean((0,1)),dim=-1)
    doc=normalize(cat-cat.mean(0),dim=-1)
    return g,idx,tr,doc,rev

def project(doc):
    # No supervised direction search. All columns remain available.
    raw=doc.flatten(0,1).double()
    _,axis=torch.linalg.eigh(raw.T@raw)
    return axis.float()

def fit(doc,r):
    # x indexed by [products,axis,channel]. Estimate per-axis conditional
    # means and both between- and within-product residual variances.
    u=doc.transpose(1,2).double()
    r=r.double()
    y=r.mean(1)
    a=u.mean(0)
    mu=y.mean(0)
    x=u-a
    m=y-mu
    n=len(r)
    cov=torch.einsum('njc,njk->jck',x,x)/n
    rhs=torch.einsum('njc,nj->jc',x,m)/n
    reg=torch.eye(2,device=r.device)[None]*cov.diagonal(dim1=-2,dim2=-1).mean(-1)[:,None,None]*.01
    beta=torch.linalg.solve(cov+reg,rhs[:,:,None]).squeeze(2)
    residual=m-(x*beta[None]).sum(2)
    within=(r-y[:,None]).square().sum((0,1))/(n*4.)
    between=(residual.square().sum(0)/(n-3)-within/5.).clamp_min(0)
    independent=(within+between)/5.
    repeated=within/5.+between
    return dict(mean=a,intercept=mu,beta=beta,independent=independent,repeated=repeated,
                within=within,between=between)

def params(x,values):
    u=(x.transpose(1,2)-values['mean'])
    return (u*values['beta']).sum(2)+values['intercept']

def likelihood(y,x,var):
    return (y/var)@x.T-.5*(x.square()/var).sum(1)[None]

def test():
    gen=torch.Generator().manual_seed(304650)
    y=torch.randn((3,8),dtype=torch.double,generator=gen)
    x=torch.randn((9,8),dtype=torch.double,generator=gen)
    var=torch.rand(8,dtype=torch.double,generator=gen)+.1
    val=likelihood(y,x,var)
    ref=-.5*((y[:,None]-x).square()/var).sum(2)
    torch.testing.assert_close(val-val[:,:1],ref-ref[:,:1])
    # Exact density of five dependent observations. The mean contains
    # all the candidate-specific information under this conditional law.
    draws=torch.randn(5,8,dtype=torch.double,generator=gen)
    w=var
    b=var.flip(0)
    sigma=w[:,None,None]*torch.eye(5,dtype=torch.double)+b[:,None,None]
    eps=(draws[None]-x[:,None]).transpose(1,2)
    ref=-.5*torch.einsum('ndi,dij,ndj->n',eps,torch.linalg.inv(sigma),eps)
    val=likelihood(draws.mean(0,keepdim=True),x,b+w/5.)[0]
    torch.testing.assert_close(val-val[0],ref-ref[0])

@torch.inference_mode()
def run(verify):
    test()
    timing=time.perf_counter()
    proof=signature()
    g,idx,tr,doc,rev=world()
    items=np.load(INDEX)
    assert items['source'].tolist()==source() and np.array_equal(items['q'],tr)
    p=items['p']
    if FIT.exists():
        obj=np.load(FIT)
        assert obj['proof'].tolist()==proof
        axis=torch.from_numpy(obj['axis']).cuda()
    else:
        assert not verify
        axis=project(doc)
    assert (axis.T@axis-torch.eye(1024,device=axis.device)).abs().max()<.00001
    d=doc@axis
    x=rev[idx]@axis
    values=fit(d[g[idx]],x)
    for k,v in values.items():
        assert torch.isfinite(v).all()
        if FIT.exists():torch.testing.assert_close(v.cpu(),torch.from_numpy(obj[k]))
    dictionary={k:v.cpu().numpy() for k,v in values.items()}
    if not FIT.exists():
        save(FIT,axis=axis.cpu().numpy(),proof=proof,**dictionary,commit=commit(),
             seconds=time.perf_counter()-timing,donors=idx)
    print('effective reviewers by axis',np.round(np.percentile(5*dictionary['independent']/dictionary['repeated'],[10,50,90]),3),flush=True)
    # Center only by the current catalog. No other request enters a logit.
    mean=params(d,values).float()
    q=rev[tr].mean(1)
    a=q@axis
    c=normalize(doc.mean(1),dim=1)
    scores=[]
    ranks=[]
    best=[]
    tic=time.perf_counter()
    for j in range(0,len(tr),96):
        sl=slice(j,j+96)
        cand=torch.from_numpy(p[sl].astype('int64')).cuda()
        arr=[normalize(q[sl],dim=-1)@c.T,*[likelihood(a[sl],mean,values[tag].float()) for tag in ('independent','repeated')]]
        logits=torch.stack(arr,dim=1)
        assert torch.isfinite(logits).all()
        # Candidate values and the 300 nominees are pre-label. Ranking only
        # on fixed tallies is performed in a second process.
        v=logits.gather(2,cand[:,None].expand(-1,3,-1))
        first=logits.topk(300,dim=-1).indices
        scores.append(v.cpu().numpy())
        best.append(first.int().cpu().numpy())
        if j%1920==0:pace()
    result=dict(tags=TAGS,q=tr,fit=sha(FIT),scores=np.concatenate(scores),top=np.concatenate(best))
    if OUT.exists():
        prev=np.load(OUT)
        for k,v in result.items():np.testing.assert_array_equal(v,prev[k])
    else:
        assert not verify
        save(OUT,**result,seconds=time.perf_counter()-tic,commit=commit(),peak=torch.cuda.max_memory_allocated()/2**20)
    print('scored and checked',len(tr),50000,'seconds',round(time.perf_counter()-timing,2),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run('--verify' in sys.argv)

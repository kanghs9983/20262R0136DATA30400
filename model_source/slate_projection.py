"""Cross-environment agreement on scarce seats, applied during training only.

For the intersection of two cold lists, compare the expected assignments of
the same K seats. The smooth K-best potential is the maximum of the linear
score plus binary entropy subject to the K constraint. Its gradient gives
fractional membership in that list. The Jensen gap is invariant to either
trajectory's arbitrary logit origin. No product labels determine the matching.
"""
import torch
from torch.nn import functional as F

def potential(a,active,k):
    # Solve the scalar dual in each row, then differentiate the envelope.
    # Use a flat potential if there is no competition for the seats.
    with torch.no_grad():
        x=a.detach()
        lo=x.masked_fill(~active,1.e4).amin(-1,keepdim=True)-24.
        hi=x.masked_fill(~active,-1.e4).amax(-1,keepdim=True)+24.
        use=(k>0)&(k<active.sum(-1,keepdim=True))
        lo=torch.where(use,lo,0.)
        hi=torch.where(use,hi,0.)
        for _ in range(20):
            price=(lo+hi)*.5
            over=((x-price).sigmoid()*active).sum(-1,keepdim=True)>k
            lo=torch.where(over,price,lo)
            hi=torch.where(over,hi,price)
        price=(lo+hi)*.5
    z=(F.softplus(a-price)*active).sum(-1,keepdim=True)+k*price
    return torch.where(use,z,0.).squeeze(-1)

def overlap(p0,p1,live0,live1,s0,s1):
    same=(p0[:,:,None]==p1[:,None,:])&live0[:,:,None]&live1[:,None,:]
    left=same.any(2)
    mate=same.long().argmax(2)
    def seats(s,live):
        order=torch.argsort(s,dim=1,descending=True,stable=True)[:,:10]
        return live.gather(1,order).sum(1,keepdim=True)
    # Neither list can be expected to support more cold slots than it owns.
    k=torch.minimum(seats(s0,live0),seats(s1,live1))
    return left,mate,k

def agreement(a,b,active,mate,k,by_rank):
    c=b.gather(1,mate)
    if by_rank:
        # Destroy the identity link while preserving both marginal score
        # distributions on exactly the same intersection.
        a=a.masked_fill(~active,-1.e4).sort(1,descending=True).values
        c=c.masked_fill(~active,-1.e4).sort(1,descending=True).values
        active=torch.arange(a.size(1),device=a.device)[None,:]<active.sum(1,keepdim=True)
    v=potential(torch.stack([a,c,(a+c)*.5]),active[None],k[None])
    return (v[0]+v[1])*.5-v[2]

def test():
    torch.manual_seed(304)
    n=17
    x=torch.randn(n,n,dtype=torch.float64,requires_grad=True)
    live=torch.arange(n)[None,:]<torch.arange(n)[:,None]
    k=torch.arange(n)[:,None]//2
    v=potential(x,live,k)
    d=torch.autograd.grad(v.sum(),x)[0]
    assert d[~live].abs().max()==0
    torch.testing.assert_close(d.sum(1),k.flatten().double(),atol=.0002,rtol=.0002)
    idx=torch.arange(n)[None,:].expand(n,-1)
    src=n-1-idx
    b=x.flip(1)
    l,r,_=overlap(idx,src,live,live.flip(1),x,b)
    assert torch.equal(live,l) and torch.equal(r[live],src[live])
    c=agreement(x,b+9,l,r,k,False)
    assert c.abs().max()<1.e-7
    y=torch.randn_like(x)
    h=agreement(x,y,l,r,k,False)
    z=agreement(x,y,l,r,k,True)
    assert (h>=z-1.e-7).all() and (z>=-1.e-7).all()
    g=torch.autograd.grad(h.sum(),x)[0]
    v=torch.randn_like(x)
    val=lambda t:agreement(t,y,l,r,k,False).sum()
    diff=(val(x+.001*v)-val(x-.001*v))/.002
    torch.testing.assert_close(diff,(g*v).sum(),atol=.0002,rtol=.0002)
    print('projection: capacity, permutation, offset, null and gradient checks pass')
if __name__=='__main__':test()

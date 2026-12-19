"""Anonymous shuffled within-menu rank statistics only. For each item, find
a rival with plausible support and a similar profile on the other four votes."""
import torch,hashlib,time,numpy as np

def rival(x):
    valid=x[:,:,0]!=255
    y=x.float()
    y=torch.where(valid[:,:,None],y,0.)
    dist=y[:,:,None,:]-y[:,None,:,:]
    # 4 * squared distance + one penalty for a rival weak on the four.
    parts=4*dist.square()+y[:,None,:,:].square()
    score=parts.sum(-1,keepdim=True)-parts
    denied=~valid[:,None,:]|torch.eye(y.shape[1],device=y.device,dtype=torch.bool)
    score.masked_fill_(denied[:,:,:,None],torch.inf)
    return score.argmin(2).masked_fill(~valid[:,:,None],0)

if __name__=='__main__':
    src='/content/dec18_arbiter.npy'
    a=np.load(src,allow_pickle=False)
    assert a.dtype==np.uint8 and a.shape==(9599,600,5)
    assert ((a==255).all(-1)==(a==255).any(-1)).all()
    assert ((a[:,:,0]!=255).sum(1)>10).all()
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    x=torch.from_numpy(a).cuda()
    out=torch.cat([rival(v) for v in x.split(16)])
    for j in range(5):
        y=x[:4].clone()
        mask=y[:,:,j]!=255
        y[:,:,j][mask]=113-y[:,:,j][mask]
        assert torch.equal(rival(y)[:,:,j],out[:4,:,j])
    valid=x[:,:,0]!=255
    assert not ((out==torch.arange(600,device=x.device)[None,:,None])&valid[:,:,None]).any()
    assert valid[torch.arange(len(x),device=x.device)[:,None,None],out][valid].all()
    o=out.cpu().numpy().astype('u2')
    np.savez_compressed('/content/dec18_arbiter_answer.npz',opponent=o,seconds=time.perf_counter()-t,
        peak=torch.cuda.max_memory_allocated()/2**20,digest=hashlib.sha256(open(src,'rb').read()).hexdigest())
    print('finished',torch.cuda.get_device_name(),int(valid.sum())*5,round(time.perf_counter()-t,2))

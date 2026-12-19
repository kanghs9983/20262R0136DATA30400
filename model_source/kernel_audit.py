"""Compare category posterior to within-category residual and its null."""
import numpy as np,time,torch
from threadpoolctl import threadpool_limits
from conditional_kernels import OUT,prepare,N,K
from omitted_gate import evaluate,historical,pools,VIEWS
CMD='python conditional_kernels.py && python kernel_audit.py'

@torch.inference_mode()
def projections(dev):
    path=OUT/f'analysis_{dev}.npz'
    if path.exists():return
    t=time.perf_counter()
    u=pools(dev,'main')
    p=np.column_stack([pools(dev,v)[0] for v in VIEWS])
    take=u[2]-N
    x=np.zeros((*p.shape,3),'f')
    used=np.zeros(p.shape,'i')
    for k in range(K):
        z=np.load(OUT/f'block{k}.npz')
        d=z['docs'];lookup=np.full(50000,-1,'i')
        lookup[d]=np.arange(len(d))
        pos=lookup[p]
        gallery=torch.as_tensor(np.load(OUT/f'gallery{k}.npy'),device='cuda')
        coef=z['coef'][take]
        for col,w in enumerate([z['topic'][take],coef[:,z['perm']],coef]):
            weights=torch.as_tensor(np.ascontiguousarray(w),device='cuda')
            for j in range(0,len(p),96):
                a=pos[j:j+96]
                # A bounded score strip is gathered immediately and discarded.
                s=weights[j:j+len(a)]@gallery.T
                b=s.gather(1,torch.as_tensor(a.clip(min=0),device='cuda',dtype=torch.long))
                x[j:j+len(a),:,col]+=np.where(a>=0,b.float().cpu().numpy(),0.)
            del weights
        used+=pos>=0
        del gallery
    assert np.all(used==1) and np.isfinite(x).all()
    np.savez(path,p=p,x=x,seconds=time.perf_counter()-t)
class Direction:
    def __init__(self,cols):self.cols=cols
    def __call__(self,p,q,k,v,dev):
        projections(dev)
        z=np.load(OUT/f'analysis_{dev}.npz')
        sl=slice(0,300) if v=='main' else slice(300,600)
        assert np.array_equal(p,z['p'][:,sl])
        return 10*z['x'][:,sl][:,:,self.cols]
def run():
    torch.set_num_threads(3);torch.cuda.reset_peak_memory_stats()
    prepare();projections(True)
    train=sum(float(np.load(OUT/f'block{k}.npz')['seconds']) for k in range(K))+float(np.load(OUT/'block0.npz')['setup'])
    for i,(key,cols,method) in enumerate([('v414_topic',[0],'Fitting-only taxonomy anchors'),
            ('v415_deranged',[0,1],'Topic plus identity derangement within the same leaf'),
            ('v416_partial',[0,2],'Topic and conditional identity via a centered joint kernel')]):
        fn=Direction(cols)
        info=evaluate(key,fn,CMD,method,train=train,peak=float(torch.cuda.max_memory_allocated()/2**20),
                     extra=dict(shared_projection_s=float(np.load(OUT/'analysis_True.npz')['seconds'])))
        if i==1:control=info
        if i==2 and info['transfer'] and all(info['stats'][v]['log_gain']>control['stats'][v]['log_gain'] for v in VIEWS):
            historical('v417_partial_market',fn,key,CMD,'Conditional identity kernels on v394')
if __name__=='__main__':
    with threadpool_limits(3):run()

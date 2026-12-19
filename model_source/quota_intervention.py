"""Hold the graph and all placements fixed. Replace only its boundary coordinate."""
import os,sys,time
if __name__=='__main__':os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np
import torch
from court_fit import model,output,receipt
from court_panel import D,file,proof
from slate_gnn import Comparison,features
from repeat_panel import panel
from identity_exchange import pause,sha,design,save,commit,threadpool_limits
from frontier_audit import F,read,assess,contrast,rank,record
from repeat_evaluation import freeze
from role_accounting import PREV

A='market_graph'
TAGS=['c21','quota_last_cold',A,'quota_final_cold']
def path(stage):return D/f'quota_context_{stage}.npz'
def loader(i,t):return output(i,t),model(i,A)
def network(i):
    w=torch.load(model(i,A),map_location='cpu',weights_only=True)
    assert w['source']==receipt(i)
    state={k.removeprefix('compare.'):v for k,v in w['net'].items() if k.startswith('compare.')}
    net=Comparison(state['mu'],state['std'])
    net.load_state_dict(state)
    return net.cuda().eval()

@torch.inference_mode()
def run(i,check,counts,b,tr,lock):
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    idx=np.flatnonzero(b[tr]==i)
    offset=len(tr)-len(idx)
    seq=panel(i)['seq'][offset:]
    assert np.array_equal(seq,np.tile(idx,4))
    limit=torch.as_tensor(counts[:,idx].reshape(-1)).long().cuda()
    anchor=np.load(output(i,A))
    assert anchor['origin']==sha(model(i,A))
    net=network(i)
    cp=np.load(file(i))
    assert cp['proof'].tolist()==proof(i)
    blocks=[torch.from_numpy(cp[k][offset:]) for k in ('pos','s','active','edge','ix','valid','attr')]
    inp=torch.from_numpy(anchor['s'])
    out=[[],[]]
    err=[]
    for lo in range(0,len(seq),64):
        if lo%2048==0:pause()
        sl=slice(lo,lo+64)
        pos,s,a,e,ix,v,h=(d[sl].cuda() for d in blocks)
        cap=limit[sl,None]
        base=inp[sl].cuda()
        x=features(e,s,a)
        def score():return net(s,a,x,ix.long(),v,h,'graph_mlp')
        old=score()
        top=s.topk(10,1)
        err.append((a.gather(1,top.indices).sum(1)-cap[:,0]).cpu())
        baseline=top.values[:,-1:]
        cold=s.masked_fill(~a,-torch.inf).topk(10,1).values
        assert torch.isfinite(cold).all()
        for j,cut in enumerate([cold[:,-1:],cold.gather(1,cap.clamp_min(1)-1)]):
            cut=torch.where(cap>0,cut,baseline)
            x[:,:,:,-2]=(s-cut).masked_fill(~a,0.)[:,:,None]
            y=base.scatter_add(1,pos.long(),(score()-old).masked_fill(~a,0.))
            same=(cut==baseline).flatten()
            assert torch.isfinite(y).all()
            torch.testing.assert_close(y[same],base[same],atol=1.e-5,rtol=0.)
            y[same]=base[same]
            out[j].append(y.cpu().numpy())
    err=torch.cat(err).numpy().reshape(4,-1)
    print(i,'changed budget',np.count_nonzero(err,axis=1),'absolute',np.abs(err).sum(1),'max',np.max(np.abs(err)),flush=True)
    for t,rows in zip(TAGS[1::2],out):
        p=output(i,t)
        pack=dict(s=np.concatenate(rows),err=err,origin=sha(model(i,A)),source=[lock,sha(output(i,A)),sha(file(i))])
        if p.exists():
            z=np.load(p)
            for k,v in pack.items():np.testing.assert_array_equal(v,z[k])
        else:
            assert not check
            save(p,**pack,fit=0.,seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()/2**20,commit=commit())

def action(check):
    _,_,tr,b,_=design()
    f=D/'recleared.npz'
    lock=sha(f)
    assert lock==read(PREV)['lock']
    same=np.load(f)
    assert np.array_equal(same['q'],np.tile(tr,2))
    counts=10-np.concatenate([same[r+'_count'][0] for r in ['race','link']]).reshape(4,len(tr))
    assert np.all((counts>=0)&(counts<=10))
    for i in range(1,4):run(i,check,counts,b,tr,lock)
    freeze(check,'repeat',tags=TAGS,output=path,loader=loader)
    z=np.load(path('repeat'))
    for r in ('race','link'):
        np.testing.assert_array_equal(z[r][2],same[r+'_pred'][0,z['where']])
    assess('repeat',check,path=path,tags=TAGS,name='quota_context',cmd='python quota_intervention.py',screen=lambda result:False)
    g,_,_,_,_=design()
    ans=np.tile(g[z['q']],2)
    res={'proof':sha(path('repeat'))}
    for r in ('race','link'):
        top=z[r]
        for j in [1,3]:
            diff=[]
            for ix in np.split(np.arange(len(ans)),2):
                def pair(k):return rank(ans[ix],top[k,ix]),top[k,ix]
                d=contrast(pair(j),pair(2))
                diff.append(d)
            print(r,TAGS[j],[(d['new'],d['lost'],d['changes']) for d in diff])
            res[r+'_'+TAGS[j]]=diff
    dst=F/'quota_context_deltas.json'
    if dst.exists():assert read(dst)==res
    else:
        assert not check
        record(dst,res)

if __name__=='__main__':
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(2):action('--verify' in sys.argv)

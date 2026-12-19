"""Can a challenger explain why a leading rival's name would appear?
Only the rival must own the term. An alternative is supported when the
buyers who utter that term without owning it bought products closer to
the alternative than to the nominal match. No cross-request inference."""
import time
import numpy as np
import torch
from citation_origin import (INDEX,sources,EDGES,sha,CAT,design,D,save,commit,threadpool_limits)
from citation_route import dest,REPORT,read,proof
from continuation_probe import score,panels,ROUTES,V,slate,record,key

TEST=D/'origin_test.json'
def file(n):return D/f'transfer_float_{n}.npz'
def lineage(n):return [sha(INDEX),sha(dest(n)),sha(slate(n))]
class Receiver:
    def __init__(self):
        z=np.load(INDEX)
        assert z['proof'].tolist()==sources()
        a=np.load(EDGES)
        self.keys=a['keys']
        self.term=a['term']
        self.phrase=a['score']
        self.lookup=z['lookup']
        self.bank=torch.from_numpy(z['bank']).cuda()
        self.vec=torch.tensor(np.load(CAT),device='cuda',dtype=torch.float16).flatten(1)/np.sqrt(2)
        ids=a['ids']
        self.scale=int(ids.max())+2
        positions=np.repeat(np.arange(len(self.keys),dtype=np.int64),np.diff(a['ptr']))
        arr=positions*self.scale+ids
        assert (np.diff(arr)>0).all()
        self.post=torch.from_numpy(arr).cuda()

    def batch(self,q,p,k,s):
        rows=np.zeros_like(p,dtype='i')
        codes=key(q,p)[~k]
        ix=self.keys.searchsorted(codes)
        assert np.array_equal(self.keys[ix],codes)
        rows[~k]=ix
        # Top 10 unreferenced challenges times at most eight distinct terms.
        order=np.argsort(np.where(k,np.inf,-s),1,kind='stable')[:,:10]
        assert not np.take_along_axis(k,order,1).any()
        focus=np.take_along_axis(rows,order,1)
        terms=self.term[focus].reshape(len(q),-1)
        cue=self.phrase[focus].reshape(len(q),-1,4)
        supported=self.lookup[terms]
        # Only titles and stores can make a name claim. Keep one charge
        # per term from the strongest claimant in the nominal top ten.
        good=((cue[:,:,2]&3)>0)&(supported>0)
        z=np.where(good,terms,-1)
        duplicate=(z[:,:,None]==z[:,None,:])&np.tril(np.ones((80,80),bool),-1)
        good&=~duplicate.any(2)
        def on(a):return torch.as_tensor(a,device='cuda')
        ref=on(rows).long()[:,:,None]*self.scale+on(terms[:,None,:])
        loc=torch.searchsorted(self.post,ref)
        missing=self.post[loc.clamp_max(len(self.post)-1)]!=ref
        live=missing&on(good[:,None,:])&~on(k[:,:,None])
        b=torch.arange(len(q),device='cuda')[:,None]
        own=on(np.repeat(order,8,axis=1))
        term=torch.arange(80,device='cuda')[None,:]
        assert not live[b,own,term].any()
        # Storage remains half precision. Nominal and alternative similarities
        # must be subtracted before rounding, including for one-row inference.
        v=self.vec[on(p).long()].float()
        trust=on(cue[:,:,0]).float()/22
        w=live.float()*trust[:,None,:]
        size=w.sum(2)
        # No normalization by the recipient's own matching count.
        den=(trust*on(good)).sum(1).clamp_min(1)[:,None]
        out=[size/den]
        for bank in self.bank:
            context=bank[on(supported).long()]
            sim=v@context.float().transpose(1,2)
            nominal=sim[b,own,term]
            edge=(sim-nominal[:,None,:]).clamp_min(0.)
            out.append((w*edge).sum(2)/den)
        return torch.stack(out,2).cpu().numpy()

def freeze():
    engine=None
    for n in ROUTES:
        if file(n).exists():
            assert np.load(file(n))['proof'].tolist()==lineage(n)
            continue
        assert sha(dest(n))==read(REPORT)[n]['sha']
        t=time.perf_counter()
        z=np.load(dest(n))
        assert z['proof'].tolist()==proof(n)
        pool=np.load(slate(n))
        q,p,k=pool['q'],pool['p'],pool['k']
        assert np.array_equal(q,z['q'])
        s=z['values'][-1]
        if engine is None:engine=Receiver()
        buf=[]
        for j in range(0,len(q),48):
            sl=slice(j,j+48)
            x=engine.batch(q[sl],p[sl],k[sl],s[sl])
            if not j:
                np.testing.assert_allclose(x[:1],engine.batch(q[:1],p[:1],k[:1],s[:1]),atol=.0002,rtol=.001)
            buf.append(x)
        x=np.vstack(buf)
        assert np.isfinite(x).all() and not x[k].any()
        save(file(n),x=x,q=q,proof=lineage(n),commit=commit(),seconds=time.perf_counter()-t,
             peak=torch.cuda.max_memory_allocated()/2**20)
        print('frozen',n,len(q),'seconds',round(time.perf_counter()-t,1),flush=True)

def audit():
    q,_,_,warm,g=panels()
    report={}
    for n in ROUTES:
        a=np.load(file(n))
        assert np.array_equal(a['q'],q) and a['proof'].tolist()==lineage(n)
        p,k=(np.load(slate(n))[u] for u in ('p','k'))
        y=(p==g[:,None])&~k
        vals=np.load(dest(n))['values']
        report[n]={'file':sha(file(n))}
        for v,ix in zip(V,np.split(np.arange(len(g)),2)):
            use=ix[y[ix].any(1)]
            s=vals[-1,use]
            eligible=~k[use]
            r=np.where(eligible,-s,np.inf).argsort(1,kind='stable').argsort(1)+1
            features=a['x'][use]
            control=np.concatenate([vals[[0,2],:,:][:,use].transpose(1,2,0),features[:,:,:1]],2)
            stats={}
            for band,mask in [('all',eligible),('cut',eligible&(r>=6)&(r<=50))]:
                stats[band+'_null']=score(control,features[:,:,1],s,mask,y[use])
                stats[band+'_origin']=score(np.concatenate([control,features[:,:,1:2]],2),
                         features[:,:,2],s,mask,y[use])
            report[n][v]=stats
            print(n,v,'z control, origin overall / cutoff',np.round([z['z'] for z in stats.values()],2))
    report['advance']=all(report[n][v]['all_origin']['z']>1.96 and
                    report[n][v]['cut_origin']['z']>0 for n in ROUTES for v in V)
    if TEST.exists():assert read(TEST)==report
    else:record(TEST,report)
    print('eligible for training',report['advance'])
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):
        freeze()
        audit()

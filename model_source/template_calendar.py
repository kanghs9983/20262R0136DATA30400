"""Conditional density of a five-event history given listing language.
A product's alternatives are complete observed histories, not independent bins.
No catalog identifiers, neighbors, absolute row positions or external models.
"""
from pathlib import Path
import time, re, json, joblib
import numpy as np
import torch
from torch import nn
from scipy.sparse import save_npz,load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits
from main import records,words
from exchange_benchmark import ROOT,LOCAL,N,DEV

OUT=ROOT/'v386_density'
OUT.mkdir(exist_ok=True)
T=ROOT/'v332_family'
G=np.load(LOCAL/'layout.npz')['gold']
assert len(np.unique(G))==len(G)
def tokens(doc):
    for col,prefix in [('title','T'),('store','S'),('features','F'),('description','D')]:
        text=words(doc[col])
        seq=re.findall(r'[\w]+|[^\w\s]+',text)[:480]
        yield prefix+'#'+str(int(np.log2(len(text)+1)*2))
        shapes=[]
        prev='^'
        for t in seq:
            if t.isdigit():
                s='N'
                if re.fullmatch('(?:19[89]|20[012])[0-9]',t):yield 'YEAR'+t
            elif t.isalpha():s='U' if t.isupper() else 'L' if t.islower() else 'T' if t.istitle() else 'M'
            elif t.isalnum():s='X'
            else:s=t[:4]
            shapes.append(s)
            h=t.casefold()
            yield 'w'+h
            yield prefix+'|'+h
            yield 'b'+prev+' '+h
            prev=h
        shape='^'+' '.join(shapes)+'$'
        for width in (3,6):
            for i in range(0,len(shape)-width+1,2):yield prefix+shape[i:i+width]

def design():
    file=OUT/'matrix.npz'
    if not file.exists():
        a=records(Path('data/catalog.json'))
        vector=TfidfVectorizer(analyzer=tokens,min_df=12,sublinear_tf=True,dtype=np.float32)
        # Derive the vocabulary and IDF solely from training listings.
        vector.fit(a[i] for i in G[:N])
        joblib.dump(vector,OUT/'vector.joblib')
        x=vector.transform(a).tocsr()
        x.sort_indices()
        save_npz(file,x,compressed=False)
        print('fit vocabulary',x.shape,x.nnz,flush=True)
    return load_npz(file)

def basis(t,ref):
    t=np.sort(t,axis=1)
    a=np.column_stack([t[:,0],t[:,2],t[:,-1],t[:,-1]-t[:,0],t[:,1]-t[:,0],t[:,-1]-t[:,-2]])
    u=np.column_stack([np.searchsorted(np.sort(known),s) for known,s in zip(ref.T,a.T)])/len(ref)
    # Smooth basis functions on the empirical fit CDF, including duration interactions.
    b=np.cos(np.pi*u[:,:,None]*np.arange(1,5)).reshape(len(t),-1)
    interactions=np.column_stack([b[:,4*i+j]*b[:,12+h] for i in range(3) for j in (0,1) for h in (0,1)])
    return np.column_stack([b,interactions]).astype('f')

def train():
    file=OUT/'density.npz'
    if file.exists():return
    torch.manual_seed(304386)
    torch.set_num_threads(3)
    torch.cuda.reset_peak_memory_stats()
    t0=time.perf_counter()
    x=design()
    dt=np.sort(np.load(T/'local.npz')['meta'][:len(G),:,0],1)
    r=dt[:N]
    ref=np.column_stack([r[:,0],r[:,2],r[:,-1],r[:,-1]-r[:,0],r[:,1]-r[:,0],r[:,-1]-r[:,-2]])
    b=basis(dt,ref)
    target=torch.as_tensor(b,device='cuda')
    net=nn.EmbeddingBag(x.shape[1],b.shape[1],mode='sum',include_last_offset=True).cuda()
    nn.init.zeros_(net.weight)
    opt=torch.optim.AdamW(net.parameters(),lr=.028,weight_decay=.04)
    rng=np.random.default_rng(304386)
    def encode(rows):
        a=x[rows]
        return net(torch.as_tensor(a.indices,device='cuda'),torch.as_tensor(a.indptr,device='cuda'),
                   per_sample_weights=torch.as_tensor(a.data,device='cuda'))
    t1=time.perf_counter()
    # Conditional on a product, contrast a complete observed event set with
    # shuffled fit histories. Penalize excess confidence in rare phrases.
    for epoch in range(5):
        loss_sum=0.
        for idx in np.array_split(rng.permutation(N),32):
            h=encode(G[idx])
            z=h@target[idx].T
            loss=nn.functional.cross_entropy(z,torch.arange(len(idx),device='cuda'))+.07*h.square().sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum+=loss.detach().item()
        print('pass',epoch+1,round(loss_sum/32,4),flush=True)
    torch.cuda.synchronize()
    t2=time.perf_counter()
    with torch.no_grad():
        item=torch.cat([encode(a) for a in np.array_split(np.arange(50000),96)])
        norm=torch.cat([torch.logsumexp(v@target[:N].T,1)-np.log(N) for v in item.split(512)])
        assert torch.isfinite(norm).all()
        a=item.cpu().numpy();c=norm.cpu().numpy()
    torch.save(net.state_dict(),OUT/'weights.pt')
    np.savez(file,item=a,query=b,norm=c,ref=ref,prep=t1-t0,train=t2-t1,seconds=time.perf_counter()-t2,
             peak=torch.cuda.max_memory_allocated()/2**20)
    print('trained',round(t2-t1,2),flush=True)

def score(z,p,q):
    a,b,c=z['item'],z['query'][q],z['norm']
    return np.einsum('ijk,ik->ij',a[p],b)-c[p]

if __name__=='__main__':
    with threadpool_limits(3):train()

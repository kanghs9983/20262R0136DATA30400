"""Catalog-only selection of passages that separate a listing from substitutes.
The neighborhood graph has no access to queries, banks, or any target labels.
"""
import numpy as np
import torch,time
from scipy.sparse import csr_matrix
from scope_data import unpack,REV,R,OUT,save,sha
from scope_trial import matrix
from identity_control import vectors,verified,threadpool_limits

DIR=R/'catalog_contrast'
DIR.mkdir(exist_ok=True)
NEAR=32
TILE=18
ARMS=['headed','spaced','distinct']
@torch.inference_mode()
def neighbors():
    path=DIR/'neighbors.npz'
    if not path.exists():
        t=time.perf_counter()
        d=torch.as_tensor(vectors('passage',50000),device='cuda')
        d=torch.nn.functional.normalize(d-d.mean(0),dim=1).half()
        ids=[]
        for i in range(0,len(d),512):
            sim=d[i:i+512]@d.T
            sim[:,i:i+len(sim)].fill_diagonal_(-2)
            ids.append(sim.topk(NEAR,1).indices.int().cpu().numpy())
        save(path,ids=np.vstack(ids),revision=REV,seconds=time.perf_counter()-t)
    z=np.load(path)
    ix=z['ids']
    assert z['revision']==REV and ix.shape==(50000,NEAR)
    assert (ix!=np.arange(len(ix))[:,None]).all()
    return ix

def build():
    verified()
    path=DIR/'inputs.npz'
    if path.exists():return
    t=time.perf_counter()
    ix=neighbors()
    print('catalog graph',round(time.perf_counter()-t,1),flush=True)
    fields=[unpack(k) for k in ('title','store','features','description')]
    bag=sum(matrix(*f) for f in fields).tocsr()
    bag.data.fill(1.)
    bag.sort_indices()
    idf=np.log(50001/(bag.getnnz(axis=0)+.5)).clip(0,7)
    w=(idf-1.5).clip(min=0.)**.75
    ans=np.zeros((3,len(ix),96),dtype='uint16')
    ans[:,:,:3]=np.load(OUT/'inputs.npz')['passage'][0,:3]
    meta=np.zeros((len(ix),3),dtype='i')
    # Disjoint blocks in original text order. A control samples evenly spaced
    # blocks of identical size and uses exactly the same listing prefix.
    for a in range(0,len(ix),512):
        near=ix[a:a+512]
        A=csr_matrix((np.ones(near.size,'f'),near.ravel(),np.arange(len(near)+1)*NEAR),
                      shape=(len(near),len(ix)))
        count=(A@bag).toarray().astype('uint8')
        for j in range(len(near)):
            i=a+j
            title,store,features,description=[words[ptr[i]:ptr[i+1]] for ptr,words in fields]
            head=np.r_[store[:4],title[:32]]
            ans[:,i,3:3+len(head)]=head
            at=3+len(head)
            ans[:,i,at]=102
            body=np.r_[features,description]
            if not len(body):continue
            size=(len(body)+TILE-1)//TILE
            tiles=np.zeros(size*TILE,dtype='i')
            tiles[:len(body)]=body
            tiles=tiles.reshape(size,-1)
            gain=w[tiles]*np.log((NEAR+1)/(1.+count[j,tiles]))
            gain[np.isin(tiles,head)]=0.
            # Count a word once per block, suppress padding and repeated boilerplate.
            order=np.argsort(tiles,axis=1)
            temp=np.take_along_axis(tiles,order,1)
            weights=np.take_along_axis(gain,order,1)*np.c_[temp[:,0]>0,np.diff(temp,axis=1)!=0]
            merit=weights.sum(1)/np.sqrt((tiles>0).sum(1).clip(min=6))
            chosen=np.sort(np.argsort(-merit,kind='stable')[:3])
            spaced=np.linspace(0,size-1,min(size,3)).round().astype(int)
            for slot,sel in [(1,spaced),(2,chosen)]:
                text=tiles[sel].ravel()
                text=text[text>0]
                pos=at+1
                ans[slot,i,pos:pos+len(text)]=text
                ans[slot,i,pos+len(text)]=102
            meta[i]=len(body),int((chosen*TILE>=140).any()),int(not np.array_equal(chosen,spaced))
    assert ans.max()<30522
    save(path,rows=ans,meta=meta,revision=REV,names=ARMS,seconds=time.perf_counter()-t)
    print('selection',round(time.perf_counter()-t,1),meta[:,1:].sum(0),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):build()

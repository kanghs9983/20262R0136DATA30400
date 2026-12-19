"""Apply the frozen v640 graph challenger on v618's official 48-way panels."""
from hashlib import sha256
import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits
from official_649_origin import T,DIR,inputs,ready,save
from identity_duel import load,witnesses,T as DUEL
from duel_worker import Duel
from choice_fusion import lookup

@torch.inference_mode()
def run():
    ids,p,k=inputs()
    path=T/'lexical.npz'
    if ready(path,ids,p):return
    panel=np.load(T/'panel.npz')
    assert np.array_equal(panel['qids'],ids)
    b=panel['p'];c=panel['coarse']
    assert b.shape==(len(ids),48) and c.shape==(*b.shape,5)
    weights=DUEL/'duel639.npz'
    assert sha256(weights.read_bytes()).hexdigest()==(DUEL/'model.sha256').read_text().strip()
    state=np.load(weights,allow_pickle=False)
    model=Duel()
    model.load_state_dict({k:torch.tensor(state[k]) for k in model.state_dict()})
    model.eval()
    source=list(load())
    q=sparse.load_npz(DIR/'counts.npz').astype('i')
    assert q.data.min()>0 and q.data.max()<=5
    q.data=1+8*(q.data-1)
    source[0]=q
    dest=T/'duel'
    dest.mkdir(exist_ok=True)
    scores=[]
    for a in range(0,len(ids),1024):
        sl=slice(a,a+1024)
        chunk=dest/f'{a}.npz'
        if not ready(chunk,ids[sl],b[sl]):
            z=[]
            for i in range(a,min(a+1024,len(ids)),64):
                r=np.arange(i,min(i+64,len(ids)))
                words,edges=witnesses(r,b[r],source)
                z.append(model.challenge(torch.tensor(words).float()/255,torch.tensor(c[r]).float()/32,
                                         torch.tensor(edges).float()).numpy())
            save(chunk,qids=ids[sl],p=b[sl],x=np.vstack(z))
        scores.append(np.load(chunk)['x'])
        if a%4096==0:print('graph',a,flush=True)
    score=np.vstack(scores)
    assert score.shape==b.shape and np.isfinite(score).all()
    x=lookup(p,b,score)
    fixed=k[p]|~np.isfinite(x)
    lexical=np.where(fixed,0.,x).astype('f')
    lexical=np.where(fixed,0.,lexical-lexical.sum(1,keepdims=True)/np.maximum((~fixed).sum(1,keepdims=True),1))
    assert not lexical[fixed].any() and np.isfinite(lexical).all()
    save(path,qids=ids,p=p,x=lexical)
    print('lexical ready',int((~fixed).sum()),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

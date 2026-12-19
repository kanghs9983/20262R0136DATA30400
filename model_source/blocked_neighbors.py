"""Disjoint event distributions on a matched lexical panel and the stronger
112-item task-only depth panel. Exclude each candidate, same nonempty store,
normalized equal titles, and high title cosine before selecting 24 neighbors.
"""
from pathlib import Path
import time,re
import numpy as np
import torch
from torch.nn.functional import normalize
from main import words,records
from family_inputs import OUT as FAMILY,LOCAL,N,H,FOLD
from fusion_benchmark import DIR
from peer_signals import profile,features,indices

OUT=Path('outputs/v348_neighbors')
DEPTH=DIR/'depth'
DATE=list(range(8))+list(range(14,20))
STYLE=list(range(8,14))
CUTOFF=.86

def codes(source):
    raw=records(Path('data/catalog.json'))
    assert len(raw)==50000
    def group(col):
        values=[''.join(re.findall('[a-z0-9]+',words(r[col]).casefold())) for r in raw]
        d={s:j+1 for j,s in enumerate(sorted(set(values)-{'','none','unknown'}))}
        return np.array([d.get(s,0) for s in values],'i')
    return group('store'),group('title'),source['store']

def blocked(doc,title,groups,g,ref,allow_store=False):
    gold=g[ref]
    assert len(gold.unique())==len(ref)
    result=[]
    for start in range(0,len(doc),384):
        ix=torch.arange(start,min(len(doc),start+384),device=doc.device)
        ts=title[ix]@title[gold].T
        score=.5*(ts+doc[ix]@doc[gold].T)
        bad=(ts>=CUTOFF)|(ix[:,None]==gold)
        if allow_store:
            # Controlled ablation of the store exclusion. Keep the normalized
            # title and cosine exclusions identical, even for same-store items.
            group=groups[2]
            score+=.18*((group[ix,None]==group[gold])&(group[ix,None]>0))
        for group in (groups[1:2] if allow_store else groups):
            bad|=(group[ix,None]==group[gold])&(group[ix,None]>0)
        score.masked_fill_(bad,-torch.inf)
        val,pos=score.topk(24,1)
        assert torch.isfinite(val).all() and not bad.gather(1,pos).any()
        result.append((ref[pos],val,ts.gather(1,pos)))
    return tuple(torch.cat(a) for a in zip(*result))

def depth_rows(k):
    q=np.flatnonzero(FOLD==k) if k<4 else np.arange(N,H+4000)
    ref=np.flatnonzero(FOLD!=k) if k<4 else np.arange(N)
    return q,ref

def depth_pool():
    p=np.column_stack([np.load(DIR/'panel.npz')['pool'],np.load(DEPTH/'pools.npz')['pool']])
    assert p.shape==(H+4000,112) and (np.diff(np.sort(p,1),axis=1)>0).all()
    assert np.array_equal(p[N:],np.load(DEPTH/'late.npz')['pool'])
    return p

@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    z=np.load(FAMILY/'local.npz')
    put=lambda x:torch.as_tensor(x,device='cuda')
    g=put(z['g'])
    signals=put(profile(z['meta']))
    doc,title=[normalize(put(z[n].astype('f'))) for n in ['desc','title']]
    groups=[put(a) for a in codes(z)]
    np.savez(OUT/'groups.npz',**{str(i):x.cpu().numpy() for i,x in enumerate(groups)})
    depth=depth_pool()
    saved={}
    for mode in ('lex','deep'):
        for k in range(5):
            dst=OUT/f'{mode}{k}.npz'
            if dst.exists():continue
            start=time.perf_counter()
            if mode=='lex':
                q,r=indices(k)
                src=np.load(FAMILY/f'peers{k}.npz')
                assert np.array_equal(q,src['q']) and np.array_equal(r,src['ref'])
                pool=src['p']
            else:
                q,r=depth_rows(k)
                pool=depth[q]
            assert not np.intersect1d(q,r).size and r.max()<N
            ref=put(r)
            key=r.tobytes()
            if key not in saved:saved[key]=blocked(doc,title,groups,g,ref)
            links=saved[key]
            chunks=[]
            for j in range(0,len(q),96):
                rows=put(q[j:j+96])
                p=put(pool[j:j+96].astype('int64'))
                chunks.append(features(p,rows,links,signals,ref).cpu().numpy())
            x=np.vstack(chunks)
            assert x.shape==(*pool.shape,20) and np.isfinite(x).all()
            np.savez(dst,x=x,q=q,p=pool,r=r,neighbors=links[0].cpu().numpy().astype('i'),
                     max_cosine=float(links[2].max()),seconds=time.perf_counter()-start,
                     peak=torch.cuda.max_memory_allocated()/2**20)
            print(mode,k,len(q),round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':run()

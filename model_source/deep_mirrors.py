"""Reconstruct the 300-item competition without using the outer predictions."""
import numpy as np
import torch
from wide_training import (training,fit_rows,start,setup,design,threadpool_limits,
                           sha,path,ROOT as WIDE,sample,pace)
from witness_mirror import validate
from bridge_embed import R
from open_proof import read,digest
from pathlib import Path

ROOT=R/'deep_graph'
ROOT.mkdir(exist_ok=True)

def mirror(i,u):return ROOT/f'outer{i}_inner{u}.npz'
def pairs(i):return [u for u in range(8) if u//2!=i]
def split(i,u,block):
    g,f,tr,b,h=design()
    a,z=validate(i,u,block)
    def part(t):return tuple(x[h[block[0]]==t] for x in block)
    fit,ev=part(u^1),part(u)
    assert np.array_equal(fit[0],a) and np.array_equal(ev[0],z)
    assert not np.intersect1d(g[np.r_[a,z]],g[tr[b[tr]==i]]).size
    return fit,ev

def check(i,u,fit,ev):
    out=mirror(i,u)
    z=np.load(out)
    assert z['model']==sha(out.with_suffix('.pt'))
    assert z['inputs'].tolist()==[sha(path(i,j)) for j in range(4) if i!=j]
    assert np.array_equal(z['q'],fit[0]) and np.array_equal(z['ev'],ev[0])
    assert np.array_equal(z['p'],ev[1]) and np.isfinite(z['scores']).all()
    g=design()[0]
    assert np.array_equal(np.sort(z['train']),np.flatnonzero((g[fit[0],None]==fit[1]).any(1)))
    assert np.array_equal(z['loc'],sample(*fit)[0][:,50:])
    return z

def run():
    for name in ('v401_overlap','v649_protected_origin'):
        r=read(Path('releases',name,'submission_check.json'))
        assert digest(r['submission'])==r['sha256']['submission']
    g,f,tr,b,h=design()
    assert not np.isin(g[tr],np.load(R/'v257_local_index/layout.npz')['gold'][-4800:]).any()
    x=None
    for i in range(4):
        block=training(i)
        for u in pairs(i):
            fit,ev=split(i,u,block)
            dst=mirror(i,u)
            if not dst.exists():
                if x is None:
                    x=start()
                    setup(x)
                fit_rows(i,x,fit,ev,dst)
            check(i,u,fit,ev)
        print('verified outer',i,flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(2):run()

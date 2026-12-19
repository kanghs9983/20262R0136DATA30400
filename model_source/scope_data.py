"""Task-only untruncated local WordPiece index. Never export text or token IDs."""
import time,json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from bridge_embed import R,L,N,verify,REV,OUT,save
from identity_control import verified
from strong_bank import design,sha

D=R/'window_learning'
D.mkdir(exist_ok=True)

def encode(tok,rows,name):
    path=D/f'{name}.npz'
    if path.exists():
        assert np.load(path)['revision']==REV
        return
    start=time.perf_counter()
    offsets=[0]
    pieces=[]
    for first in range(0,len(rows),384):
        group=tok.encode_batch(rows[first:first+384],add_special_tokens=False)
        for r in group:
            ids=np.asarray(r.ids,dtype='uint16')
            ids=ids[ids>103]
            pieces.append(ids)
            offsets.append(offsets[-1]+len(ids))
    lengths=np.diff(offsets)
    save(path,ptr=np.array(offsets,dtype='i8'),ids=np.concatenate(pieces),
         revision=REV,seconds=time.perf_counter()-start)
    print(name,len(rows),'total',int(lengths.sum()),'percentiles',np.percentile(lengths,[50,90,99]).astype(int),flush=True)

def unpack(name):
    z=np.load(D/f'{name}.npz')
    assert z['revision']==REV
    return z['ptr'],z['ids']

def run():
    verified()
    folder=verify()
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    tok.no_padding();tok.no_truncation()
    assert tok.get_vocab_size()<65536
    table=np.load(L/'layout.npz')
    train={r['query_id']:r for r in json.loads(Path('data/train_gold.json').read_bytes())}
    rows=[train[k] for k in table['qids'][:N]]
    catalog=json.loads(Path('data/catalog.json').read_bytes())
    g,f,tr,b,h=design()
    assert all(catalog[g[i]]['item_id']==r['item_id'] for i,r in enumerate(rows))
    assert len(catalog)==50000 and all(len(r['reviews'])==5 for r in rows)
    encode(tok,[w['text'] for z in rows for w in z['reviews']],'review')
    for name in ('title','store','features','description'):
        encode(tok,[a[name] for a in catalog],name)
    p,words=unpack('review')
    old=np.load(R/'domain_bridge/tokens.npz')['x'][:,3:]
    assert len(p)==5*N+1
    assert all(np.array_equal(words[u:min(v,u+92)],z[z>103]) for u,v,z in zip(p,p[1:],old))
    counts=np.diff(p).reshape(-1,5)[tr]
    cache=R/'oof_race/slate_train.npz'
    assert np.array_equal(np.load(cache)['q'],np.tile(tr,2))
    out=dict(reviews_long=float((counts>92).mean()),queries_long=float((counts>92).any(1).mean()),
             tail_fraction=float((counts-92).clip(0).sum()/counts.sum()),
             catalog=sha(OUT/'inputs.npz'),slate=sha(cache))
    path=D/'index.json'
    if not path.exists():path.write_text(json.dumps(out,indent=2),encoding='utf8')
    else:assert json.loads(path.read_bytes())==out
    print('training fractions',*[round(out[k],4) for k in ('reviews_long','queries_long','tail_fraction')])

if __name__=='__main__':run()

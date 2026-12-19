"""Local claim parsing. Preserve role, explicit absence and the review boundary.
No text or identifiers are written to diagnostics. Role masks are fixed before scoring.
"""
from collections import defaultdict
from pathlib import Path
import re,json,time,pickle
import numpy as np
from variant_episodes import norm,parse,equiv
R=Path('outputs')
D=R/'identity_lab'
L=R/'v257_local_index'
D.mkdir(exist_ok=True)
N=15199
SEED=305011
SUBJECT,OTHER,HOST,DENIED=range(4)
neg=re.compile(r"\b(?:no|not|never|without|isn't|wasn't|doesn't|won't|can't|cannot|aren't|does not|didn't|lacks?|missing|incompatible with|doesn't come with)\b(?:\s+[\w'-]+){0,3}\s*$")
other=re.compile(r"\b(?:instead of|replaces?|replaced|replacing|upgraded from|switched from|my old|versus|compared (?:with|to)|unlike|rather than|previous|expected|thought|wish|wanted|previously|another|would prefer|other|ordered the wrong)\b(?:\s+[\w'-]+){0,4}\s*$")
host=re.compile(r"\b(?:for|fits?|works? (?:with|on)|compatible with|connect(?:s|ed)? to|use (?:with|on)|attach(?:es)? to|to fit|designed for|goes with|into|on my|on our)\b(?:\s+[\w'-]+){0,3}\s*$")
focus=re.compile(r"\b(?:this|mine|received|came|got|purchased|bought|ordered|chose|it's|is made of|included|has|have)\b(?:\s+[\w'-]+){0,3}\s*$")
boundary=re.compile(r"[,.;:!?]|\b(?:but|although|whereas|however|instead)\b")
capability=re.compile(r"\b(?:wireless|wired|bluetooth|rechargeable|disposable|battery[- ]operated|cordless|corded|dishwasher[- ]safe|microwave[- ]safe|waterproof|refillable|removable|adjustable|dimmable|non[- ]stick|foldable|washable|reversible|backlit|scented|unscented|batteries|charger|adapter|remote control|carrying case|lid|mounting hardware|usb[- ]?c|micro[- ]usb|lightning)\b")
opposites=[['wireless','wired'],['cordless','corded'],['scented','unscented'],['usbc','microusb','lightning']]
types={t:'choice'+str(i) for i,l in enumerate(opposites) for t in l}
def role(text,pos):
    s=boundary.split(text[max(0,pos-70):pos])[-1]
    if other.search(s):return OTHER,1
    if neg.search(s) and not s.endswith('not only '):return DENIED,1
    if host.search(s):return HOST,1
    return SUBJECT,int(bool(focus.search(s)))

def claims(text):
    text=norm(text)
    facts=defaultdict(set)
    for key,v,a,b in parse(text):
        if key=='size':continue
        r,f=role(text,a)
        facts[key].add((v,r,f))
    for m in capability.finditer(text):
        v=m[0].replace(' ','').replace('-','')
        r,f=role(text,m.start())
        if re.match(r" (?:is |are )?not (?:included|provided|supplied)",text[m.end():]):r=DENIED
        facts[types.get(v,'has_'+v)].add((v,r,f))
    return {k:tuple(sorted(v)) for k,v in facts.items()}

def extract():
    path=D/'claims.pkl'
    if path.exists():return
    t=time.perf_counter()
    cats=json.loads(Path('data/catalog.json').read_bytes())
    z=np.load(L/'layout.npz')
    rows={a['query_id']:a for a in json.loads(Path('data/train_gold.json').read_bytes())}
    # Only development and training sources. Never tokenize historical queries here.
    src=[rows[i] for i in z['qids'][:N+800]]
    assert all(a['item_id']==cats[i]['item_id'] for a,i in zip(src,z['gold'][:N+800]))
    _,leaf=np.unique([a['category_path'] for a in src[:N]],return_inverse=True)
    q=[[claims(r['text']) for r in a['reviews']] for a in src]
    print('encoded bundles',len(q),flush=True)
    catalog=[]
    for i,c in enumerate(cats):
        # No store-as-brand assumption. Depend on item claims, not seller identity.
        catalog.append((claims(c['title']),claims(c['features']+'; '+c['description'])))
    tmp=path.with_suffix('.part')
    with tmp.open('wb') as f:pickle.dump((q,catalog,leaf),f,protocol=5)
    tmp.rename(path)
    print('catalog',len(catalog),'seconds',round(time.perf_counter()-t,1),flush=True)

def load():
    with (D/'claims.pkl').open('rb') as f:return pickle.load(f)

if __name__=='__main__':extract()

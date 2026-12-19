"""v256. Build real item pairs using catalog attributes, before looking at review evidence."""
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
import json,re,unicodedata
import numpy as np
from variant_specs import MEASUREMENT,NORMALIZED_UNITS,PACK_PREFIX,PACK_SUFFIX,read_number,unit_name,FRACTIONS

ROOT=Path("outputs")
OUT=ROOT/"v256_variant_pairs"
WORD=re.compile(r"[a-z0-9]+")
LIMIT=.35
SEED=304256
# Same dictionaries as the previous specification probes. Store is not a brand field.
COLORS="black white red blue green yellow purple pink orange gray grey silver gold brown beige navy ivory"
MATERIAL="stainless steel|aluminum|aluminium|cast iron|silicone|cotton|polyester|nylon|tempered glass|glass|leather|bamboo|ceramic|plastic|rubber|wood"
PATTERNS=[
    ("model",re.compile(r"\b[a-z]{2,6}[-.]?\d{2,7}[a-z]?\b")),
    ("device",re.compile(r"\b(?:iphone|ipad|galaxy|pixel|kindle|playstation|xbox)\s+\d{1,3}(?:\s+(?:pro|max|plus|mini|ultra)){0,2}\b")),
    ("power",re.compile(r"\b(\d+(?:\.\d+)?)\s*[- ]?(w|watts?|v|volts?)\b")),
    ("count",PACK_PREFIX),("count",PACK_SUFFIX),("measure",MEASUREMENT),
    ("color",re.compile(r"\b(?:"+ "|".join(COLORS.split())+r")\b")),
    ("size",re.compile(r"\b(?:extra[ -]small|extra[ -]large|x[ -]small|x[ -]large|xxl|xl|xs|small|medium|large)\b")),
    ("material",re.compile(r"\b(?:"+MATERIAL+r")\b"))]
ALIASES={"grey":"gray","aluminium":"aluminum","xlarge":"xl","xsmall":"xs","extralarge":"xl","extrasmall":"xs"}


def norm(text):
    return " ".join(unicodedata.normalize("NFKC",text.translate(FRACTIONS)).casefold().split())


def parse(text):
    spans=[]
    for kind,regex in PATTERNS:
        for m in regex.finditer(text):
            a,b=m.span()
            if any(a<right and left<b for _,_,left,right in spans):
                continue
            key=kind
            if kind=="measure":
                u=unit_name(m[2])
                if u=="in":
                    continue
                key,factor=NORMALIZED_UNITS[u]
                value=read_number(m[1])*factor
            elif kind=="count":
                value=float(m[1])
            elif kind=="power":
                key="volts" if m[2].startswith("v") else "watts"
                value=float(m[1])
            else:
                value="".join(WORD.findall(m[0]))
                value=ALIASES.get(value,value)
            if value:
                spans.append((key,value,a,b))
    return sorted(spans,key=lambda x:x[2])


def equiv(a,b):
    if a[0]!=b[0]:
        return False
    if isinstance(a[1],str) or a[0]=="count":
        return a[1]==b[1]
    return abs(a[1]-b[1])<=.04*max(a[1],b[1])


def conflict(x,y):
    # Same field on both sides, with no shared value. Missing never implies conflict.
    kinds={u[0] for u in x}&{u[0] for u in y}
    return sorted(k for k in kinds if not any(equiv(a,b) for a in x if a[0]==k for b in y))


def corpus():
    catalog=json.load(open("data/catalog.json",encoding="utf8"))
    train=json.load(open("data/train_gold.json",encoding="utf8"))
    lookup={row["item_id"]:i for i,row in enumerate(catalog)}
    rows={lookup[z["item_id"]]:z for z in train}
    assert len(lookup)==50000 and len(rows)==20000
    block={str(x).casefold() for x in lookup}|{str(z["query_id"]).casefold() for z in train}
    id_pattern=re.compile(r"(?<!\w)[a-z0-9_-]*\d[a-z0-9_-]*(?!\w)")
    def clean(t):
        return id_pattern.sub(lambda m:" " if m[0] in block else m[0],norm(t))
    return catalog,rows,clean


def names(items,catalog,clean):
    title={i:clean(catalog[i]["title"]) for i in items}
    terms={i:set(WORD.findall(t)) for i,t in title.items()}
    fields={i:parse(t) for i,t in title.items()}
    return title,terms,fields


def jaccard(x,y):
    return len(x&y)/max(1,len(x|y))


def pairs():
    OUT.mkdir(exist_ok=True)
    catalog,rows,clean=corpus()
    z=np.load(ROOT/"v255_leaf_transfer/edges.npz")
    ids=z["anchors"]
    layout=np.load(ROOT/"v214_sparse_memory/layout.npz")["ids"]
    assert len(ids)==len(set(ids))==11843
    assert not np.intersect1d(ids,np.r_[layout[z["test"]],layout[15200:]]).size
    groups=defaultdict(list)
    store={i:norm(catalog[i]["store"]) for i in ids}
    for i in ids:
        if store[i]:
            groups[store[i],rows[i]["category_path"]].append(i)
    title,terms,fields=names(ids,catalog,clean)
    examples=[]
    n=0
    for group in groups.values():
        for i,j in combinations(group,2):
            n+=1
            sim=jaccard(terms[i],terms[j])
            if sim>=LIMIT:
                examples.append((i,j,sim,conflict(fields[i],fields[j])))
    # Candidate construction has never accessed review text. Use all natural
    # related pairs to learn comparisons. Predeclare the typed subset for testing.
    pair=np.asarray([p[:2] for p in examples],dtype=np.int32)
    typed=np.array([bool(p[3]) for p in examples])
    stores=np.unique([store[i] for i in pair[:,0]],return_inverse=True)[1]
    from sklearn.model_selection import GroupKFold
    fold=np.empty(len(pair),dtype=np.int8)
    for k,(fit,hold) in enumerate(GroupKFold(5).split(pair,groups=stores)):
        assert not np.intersect1d(pair[fit],pair[hold]).size
        assert not np.intersect1d(stores[fit],stores[hold]).size
        fold[hold]=k
    np.savez(OUT/"groups.npz",pairs=pair,typed=typed,store=stores,fold=fold,
             overlap=[e[2] for e in examples])
    summary=dict(same_store_and_leaf=n,similar=len(pair),similar_items=len(np.unique(pair)),
                 typed=int(typed.sum()),typed_items=len(np.unique(pair[typed])),typed_stores=len(np.unique(stores[typed])),
                 fields=Counter(t for p in examples for t in p[3]),fold_counts=np.bincount(fold[typed]).tolist())
    print(summary)
    (OUT/"groups.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    pairs()

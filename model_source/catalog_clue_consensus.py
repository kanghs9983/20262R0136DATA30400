"""Score product clues shared across separate reviews using the supplied catalog."""

from collections import Counter
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from main import words


TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
CODE = re.compile(r"(?=.*[a-z])(?=.*\d)[a-z0-9-]{4,}")
WIDTH = 5


def terms(text):
    tokens = TOKEN.findall(words(text).casefold())
    good = lambda word: word not in ENGLISH_STOP_WORDS and len(word) >= 2
    result = {word for word in tokens if good(word)}
    result.update(f"{a} {b}" for a,b in zip(tokens,tokens[1:]) if good(a) and good(b))
    return result


def catalog_index(catalog):
    title, metadata, count = [], [], Counter()
    for row in catalog:
        primary = terms(row["title"])
        supporting = terms(words(row.get("features", ""))[:1000]+" "+words(row.get("description", ""))[:600])
        title.append(primary)
        metadata.append(supporting)
        count.update(primary | supporting)
    return title,metadata,{k: np.log((len(catalog)+1)/(v+1)) for k,v in count.items()}


def clues(reviews, idf):
    review_terms = []
    for review in reviews:
        specific = [(tag, v) for tag in terms(review) if (v:=idf.get(tag, 0.)) >= 5.]
        review_terms.append(dict(sorted(specific,key=lambda x:(-x[1],x[0]))[:18]))
    return review_terms


def score(catalog, reviews, products):
    title, metadata, idf = catalog
    features=np.zeros((*products.shape,WIDTH),np.float32)
    for i,texts in enumerate(reviews):
        cue=clues(texts,idf)
        vocab=sorted(set().union(*cue))
        valid=products[i]>=0
        if not vocab or not valid.any():
            continue
        ids=products[i,valid]
        main=np.array([[t in title[p] for t in vocab] for p in ids])
        extra=np.array([[t in metadata[p] for t in vocab] for p in ids])
        present=main|extra
        # Count a repeated clue once across reviews and soften matches common among rivals.
        membership=np.array([[t in review for t in vocab] for review in cue])
        bonus=np.array([1.3 if CODE.fullmatch(t) or " " in t else 1. for t in vocab])
        weight=(membership*bonus*np.array([idf[t] for t in vocab]))/membership.sum(0)
        frequency=present.mean(0)
        relative_weight=weight*(.25+.75*(1-frequency))
        total=np.maximum(relative_weight.sum(1),1e-7)
        quality=np.maximum(main,extra*.82)
        overlap=(quality @ relative_weight.T)/total
        by_review=np.sort(overlap,axis=1)
        strict_membership=membership.sum(0)==1
        independent=(quality @ (relative_weight*strict_membership).T)/total
        supported=(independent>=.12).sum(1)
        corroboration=(quality @ (relative_weight*(membership.sum(0)>1)).T)/total
        features[i,valid]=np.column_stack((by_review[:,-1],by_review[:,-2:].mean(1),overlap.mean(1),
                                           supported,corroboration.max(1)))
    return features

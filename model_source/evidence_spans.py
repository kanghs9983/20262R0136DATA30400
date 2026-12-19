"""Score the review passages that directly support each catalog candidate."""

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from main import words


BOUNDARY = re.compile(r"(?<=[.!?])\s+|[\r\n]+")


def passages(review):
    text = words(review).strip()
    sections = [part for part in BOUNDARY.split(text) if len(part.split()) >= 4]
    if not sections:
        return [text]
    result = []
    for section in sections:
        tokens = section.split()
        result.extend(" ".join(tokens[i:i + 64]) for i in range(0, len(tokens), 56))
    if len(result) > 20:
        result = result[:12] + result[-8:]
    return result


def pool_reviews(score, offsets):
    per_review = np.maximum.reduceat(score, offsets[:-1], axis=0)
    return per_review.max(0), np.partition(per_review, 3, axis=0)[3], per_review.mean(0)


def span_features(catalog, queries, items, ends, path):
    ids = [row["query_id"] for row in queries]
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if (data["query_ids"].tolist() != ids or not np.array_equal(data["items"], items)
                    or not np.array_equal(data["ends"], ends)):
                raise ValueError(f"Feature cache {path} does not match its inputs")
            return data["features"]

    titles = [words(row["title"]) for row in catalog]
    documents = [f"{title} {words(row['store'])} {words(row['features'])[:1400]}" for row, title in zip(catalog, titles)]
    word_model = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=.45, max_features=140000,
        sublinear_tf=True, strip_accents="unicode", dtype=np.float32)
    body = word_model.fit_transform(documents)
    title = word_model.transform(titles)
    char_model = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=85000,
        strip_accents="unicode", sublinear_tf=True, dtype=np.float32)
    char_title = char_model.fit_transform(titles)

    result = np.empty((len(items), 12), dtype=np.float32)
    for first in range(0, len(queries), 64):
        blocks = [[passages(review) for review in row["reviews"]] for row in queries[first:first + 64]]
        texts = [piece for block in blocks for review in block for piece in review]
        word_span = word_model.transform(texts)
        char_span = char_model.transform(texts)
        offset = 0
        for i, block in enumerate(blocks, first):
            review_ends = np.r_[0, np.cumsum([len(review) for review in block])]
            selection = slice(offset, offset + review_ends[-1])
            offset += review_ends[-1]
            a, b = ends[i:i + 2]
            docs = items[a:b]
            title_match = (word_span[selection] @ title[docs].T).toarray()
            body_match = (word_span[selection] @ body[docs].T).toarray()
            char_match = (char_span[selection] @ char_title[docs].T).toarray()
            third = np.partition(title_match, -3, axis=1)[:, -3]
            specificity = np.maximum(title_match - .65 * third[:, None], 0.)
            channels = (title_match, body_match, char_match, specificity)
            result[a:b] = np.column_stack([column for channel in channels
                for column in pool_reviews(channel, review_ends)])
        if first and first % 4096 == 0:
            print(f"Scored passages for {first:,}/{len(queries):,} queries", flush=True)

    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, features=result, query_ids=ids, items=items, ends=ends)
    temporary.replace(path)
    return result

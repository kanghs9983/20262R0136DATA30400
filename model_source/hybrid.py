"""Fuse full-catalog retrievers and learn a pointwise score on their candidates."""
import json
from argparse import Namespace

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

from main import bm25_index, catalog_texts, fit_encoder, load_encoder, queries, top, words
from neural import encode


class LexicalIndex:
    def __init__(self, catalog, docs, pair_features):
        self.title_texts = [words(row["title"]) for row in catalog]
        self.words = CountVectorizer(dtype=np.float32, ngram_range=(1, 2), strip_accents="unicode",
            min_df=2, max_df=.20, max_features=100000, token_pattern=r"(?u)\b\w+\b")
        counts = self.words.fit_transform(docs)
        self.bm25 = bm25_index(counts)
        # Review and title TF-IDF use the same catalog IDF.
        self.tfidf = TfidfTransformer(sublinear_tf=True).fit(counts)
        self.titles = self.tfidf.transform(self.words.transform(self.title_texts)).tocsr()
        self.title_index = self.titles.T.tocsr()
        if pair_features:
            self.chars = TfidfVectorizer(dtype=np.float32, analyzer="char_wb", ngram_range=(3, 4),
                min_df=2, max_df=.30, max_features=80000, sublinear_tf=True, strip_accents="unicode")
            self.title_chars = self.chars.fit_transform(self.title_texts).tocsr()

    def score(self, batch):
        counts = self.words.transform(batch)
        title = (self.tfidf.transform(counts) @ self.title_index).toarray()
        counts.data = np.log1p(counts.data)
        return (counts @ self.bm25).toarray(), title


def dense_vectors(state, texts):
    counts = state["vectorizer"].transform(texts)
    vectors = state["tfidf"].transform(counts).astype(np.float32).tocsr()
    return encode(state["model"], vectors)


def reverse_scores(queries, documents, weight, mutual_weight):
    """Downweight products scoring highly for many unlabeled queries."""
    if not weight and not mutual_weight:
        return 0.0, None
    k = min(10, len(queries))
    penalties = []
    neighbors = []
    for start in range(0, len(documents), 256):
        scores = documents[start:start + 256] @ queries.T
        if mutual_weight:
            ranked = top(scores, 20)
            neighbors.append(ranked.astype(np.int32))
            best = np.take_along_axis(scores, ranked[:, :k], axis=1)
        else:
            best = np.partition(scores, len(queries) - k, axis=1)[:, -k:]
        penalties.append(best.mean(axis=1))
    return weight * np.concatenate(penalties), np.vstack(neighbors) if neighbors else None


def pooled_vectors(states, texts):
    vectors = [dense_vectors(state, texts) for state in states]
    if len(vectors) == 1:
        return vectors[0]
    return np.concatenate(vectors, axis=1) / np.float32(np.sqrt(len(vectors)))


def salient_terms(state, texts, limit):
    counts = state["vectorizer"].transform(texts)
    matrix = state["tfidf"].transform(counts).tocsr()
    indices = np.zeros((len(texts), limit), dtype=np.int32)
    weights = np.zeros((len(texts), limit), dtype=np.float32)
    for i, (first, last) in enumerate(zip(matrix.indptr[:-1], matrix.indptr[1:])):
        values = matrix.data[first:last]
        selected = np.argsort(-values, kind="stable")[:limit]
        indices[i, :len(selected)] = matrix.indices[first:last][selected] + 1
        if len(selected):
            weights[i, :len(selected)] = values[selected] / values[selected].sum()
    return indices, weights


class TokenMatcher:
    """Bidirectional MaxSim using LTR word vectors; terms are weighted by TF-IDF."""
    def __init__(self, state, titles):
        self.state = state
        self.title_ids, self.title_weights = salient_terms(state, titles, 20)
        embeddings = state["model"].embedding.weight.detach().numpy()
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        self.embeddings = np.vstack([
            np.zeros((1, embeddings.shape[1]), dtype=np.float32),
            embeddings / np.maximum(norms, 1e-12),
        ])

    def score(self, texts, query_rows, candidates, *, compare_uniform=False):
        query_ids, query_weights = salient_terms(self.state, texts, 20)
        scores = []
        for start in range(0, len(candidates), 256):
            docs = candidates[start:start + 256]
            rows = query_rows[start:start + 256]
            left = self.embeddings[query_ids[rows]]
            right = self.embeddings[self.title_ids[docs]]
            similarity = np.maximum(left @ right.transpose(0, 2, 1), 0)
            query_max, title_max = similarity.max(axis=2), similarity.max(axis=1)
            values = [(query_max * query_weights[rows]).sum(axis=1),
                      (title_max * self.title_weights[docs]).sum(axis=1)]
            if compare_uniform:
                for maxima, mask in ((query_max, query_ids[rows] > 0), (title_max, self.title_ids[docs] > 0)):
                    values.append((maxima * mask).sum(1) / np.maximum(mask.sum(1), 1))
            scores.append(np.column_stack(values))
        return np.vstack(scores)


def rank_candidates(lexical, states, documents, rows, with_features, gold=None,
                    reverse_weight=0.0, dense_candidates=100, late_interaction=False,
                    mutual_weight=0.0, score_rows=None):
    texts = queries(rows)
    query_vectors = pooled_vectors(states, texts)
    penalty, reverse_ranks = reverse_scores(query_vectors, documents, reverse_weight, mutual_weight)
    matcher = TokenMatcher(states[0], lexical.title_texts) if late_interaction else None
    predictions = []
    result_features, result_candidates = [], []
    diagnostics = dict(ltr_top10=0, lexical_bm25_top10=0, title_top10=0, candidate_hits=0)
    for start in range(0, len(rows), 32):
        stop = min(start + 32, len(rows))
        raw_dense = query_vectors[start:stop] @ documents.T
        dense = raw_dense - penalty
        bm25, title = lexical.score(texts[start:stop])
        scores = [dense, bm25, title]
        lists = [top(s, k) for s, k in zip(scores, (dense_candidates, 40, 40))]
        batch_features, candidate_lists = [], []
        for j, ranks in enumerate(zip(*lists)):
            candidates = np.unique(np.concatenate(ranks))
            candidate_lists.append(candidates)
            fusion = np.zeros(len(candidates), dtype=np.float32)
            features = []
            for score, ranked, weight in zip(scores, ranks, (.70, .18, .12)):
                positions = np.searchsorted(candidates, ranked)
                reciprocal = np.zeros(len(candidates), dtype=np.float32)
                reciprocal[positions] = 1 / (12 + np.arange(1, len(ranked) + 1))
                fusion += weight * reciprocal
                if with_features:
                    candidate_scores = score[j, candidates]
                    best = score[j, ranked[0]]
                    features.extend([candidate_scores, reciprocal, candidate_scores - best,
                        np.repeat(best, len(candidates))])
            if reverse_ranks is not None:
                matches, ranks_from_product = np.where(reverse_ranks[candidates] == start + j)
                fusion[matches] += mutual_weight / (5 + ranks_from_product)
            if score_rows is not None:
                score_rows.append((candidates, fusion))
            predictions.append(candidates[np.lexsort((candidates, -fusion))[:10]])
            if gold is not None:
                answer = gold[start + j]
                for key, ranked in zip(("ltr_top10", "lexical_bm25_top10", "title_top10"), ranks):
                    diagnostics[key] += int(answer in ranked[:10])
                diagnostics["candidate_hits"] += int(answer in candidates)
            if with_features:
                batch_features.append(np.column_stack([*features, fusion, raw_dense[j, candidates]]))
        if with_features:
            flat = np.concatenate(candidate_lists)
            offsets = np.repeat(np.arange(stop - start), [len(x) for x in candidate_lists])
            query_chars = lexical.chars.transform(texts[start:stop])
            char = np.asarray(query_chars[offsets].multiply(lexical.title_chars[flat]).sum(axis=1)).ravel()
            review_texts = [words(review) for row in rows[start:stop] for review in row["reviews"]]
            review_titles = lexical.tfidf.transform(lexical.words.transform(review_texts))
            review_vectors = pooled_vectors(states, review_texts)
            per_review_title = []
            per_review_dense = []
            for review in range(5):
                by_review = offsets * 5 + review
                matches = review_titles[by_review].multiply(lexical.titles[flat])
                per_review_title.append(np.asarray(matches.sum(axis=1)).ravel())
                per_review_dense.append(np.einsum("ij,ij->i", review_vectors[by_review], documents[flat]))
            features = np.column_stack([np.vstack(batch_features), char,
                np.max(per_review_title, axis=0), np.mean(per_review_title, axis=0),
                np.max(per_review_dense, axis=0), np.mean(per_review_dense, axis=0)])
            if matcher is not None:
                features = np.column_stack([features, matcher.score(texts[start:stop], offsets, flat)])
            result_features.append(features)
            result_candidates.extend(candidate_lists)
    return np.asarray(predictions), result_features, result_candidates, diagnostics


def train_reranker(lexical, docs, train, lookup, args):
    # Train on genuinely unseen encoder queries, instead of fitting the second
    # stage to inflated similarities from the first stage's training examples.
    groups = [row["item_id"] for row in train]
    fit, held_out = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=43)
        .split(train, groups=groups))
    encoder_train = [train[i] for i in fit]
    ranking_train = [train[i] for i in held_out]
    state, weighted = fit_encoder(docs, encoder_train, lookup, args, supervised=True)
    documents = encode(state["model"], weighted)
    gold = [lookup[str(row["item_id"])] for row in ranking_train]
    _, features, candidates, diagnostics = rank_candidates(lexical, [state], documents,
        ranking_train, with_features=True, gold=gold, reverse_weight=args.reverse_weight,
        dense_candidates=args.dense_candidates, late_interaction=args.late_interaction)
    labels = np.concatenate([ranked == answer for ranked, answer in zip(candidates, gold)])
    if not labels.any():
        raise ValueError("There are no positive candidates for reranker training")
    reranker = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=15, learning_rate=.10,
        l2_regularization=2, early_stopping=False, random_state=43)
    reranker.fit(np.vstack(features), labels, sample_weight=np.where(labels, 20., 1.))
    print(f"Reranker training candidate hits: {diagnostics['candidate_hits']}/{len(gold)}", flush=True)
    return reranker


def reranking_model(lexical, docs, train, lookup, state, args):
    parameters = {"reverse_weight": args.reverse_weight, "dense_candidates": args.dense_candidates,
        "late_interaction": args.late_interaction, "document_mode": state.get("document_mode", "metadata"),
        "dimensions": state["model"].embedding.embedding_dim}
    eligible_ids = {str(row["query_id"]) for row in train}
    if args.ranking_model is not None:
        saved = joblib.load(args.ranking_model)
        if saved["parameters"] != parameters or not set(saved["training_queries"]) <= eligible_ids:
            raise ValueError("Reranker checkpoint settings or training split differ")
        return saved["model"]
    train_args = Namespace(**{**vars(args),
        "dimensions": parameters["dimensions"],
        "document_mode": parameters["document_mode"],
        "dense_epochs": len(state["dense_loss"]),
        "ltr_epochs": len(state["ltr_loss"]),
    })
    reranker = train_reranker(lexical, docs, train, lookup, train_args)
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": reranker, "parameters": parameters, "training_queries": sorted(eligible_ids)},
        args.out / f"{args.action}_rerank_model.joblib")
    return reranker


def retrieve_hybrid(catalog, train, target, lookup, args):
    docs = catalog_texts(catalog)
    use_reranker = args.method == "rerank"
    lexical = LexicalIndex(catalog, docs, use_reranker)
    print("Built word BM25 and title TF-IDF indexes", flush=True)
    if args.encoder is not None:
        state, weighted = load_encoder(args.encoder, catalog, train, lookup)
    else:
        state, weighted = fit_encoder(catalog_texts(catalog, args.document_mode), train,
            lookup, args, supervised=True)
    states = [state]
    documents = encode(state["model"], weighted)
    if args.extra_encoder is not None:
        extra, extra_docs = load_encoder(args.extra_encoder, catalog, train, lookup)
        states.append(extra)
        documents = np.concatenate([documents, encode(extra["model"], extra_docs)], axis=1)
        documents /= np.float32(np.sqrt(len(states)))
    reranker_docs = catalog_texts(catalog, state.get("document_mode", "metadata"))
    reranker = reranking_model(lexical, reranker_docs, train, lookup, state, args) if use_reranker else None
    gold = [lookup[str(row["item_id"])] for row in target] if args.action == "validate" else None
    score_rows = [] if args.score_dump is not None and not use_reranker else None
    predictions, features, candidates, diagnostics = rank_candidates(lexical, states, documents,
        target, with_features=use_reranker, gold=gold, reverse_weight=args.reverse_weight,
        dense_candidates=args.dense_candidates, late_interaction=args.late_interaction,
        mutual_weight=args.mutual_weight, score_rows=score_rows)
    if reranker is not None:
        probabilities = reranker.predict_proba(np.vstack(features))[:, 1]
        splits = np.cumsum([len(ranked) for ranked in candidates[:-1]])
        probability_rows = np.split(probabilities, splits)
        reranked = [ranked[np.lexsort((ranked, -p))[:10]]
            for ranked, p in zip(candidates, probability_rows)]
        if args.score_dump is not None:
            score_rows = list(zip(candidates, probability_rows))
    if score_rows is not None:
        from score_graph import save_graph
        save_graph(args.score_dump, [row["query_id"] for row in target], list(lookup), score_rows)
    if gold is not None:
        diagnostics["query_count"] = len(gold)
        diagnostics["fusion_hits"] = sum(int(y in ranked) for ranked, y in zip(predictions, gold))
        print("Candidate diagnostics:", diagnostics, flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"validate_{args.method}_candidates.json").write_text(
            json.dumps(diagnostics, indent=2), encoding="utf-8")
    return np.asarray(reranked) if reranker is not None else predictions

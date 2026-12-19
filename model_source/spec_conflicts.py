"""Resolve close product variants with explicit specification conflicts."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from attribute_ranker import COLORS, normalize
from audit_ranker import validation_inputs
from candidate_graph import OUT as V25
from catalog_history import OUT as HISTORY
from check_submission import check
from cold_cutoff import cutoff_swap
from field_attention import v25_cases
from guarded_reference import SUBMISSION as V27_CSV, keep_proposals, proposal_indices
from main import records, submit, words
from metadata_allocation import DATA, V04
from reference_attention import OUT as REFERENCE
from v04_rival_fusion import read_anchors
from variant_specs import matches, specifications


OUT = Path("outputs/v28_spec_conflicts")
SUBMISSION = Path("submission/v28_spec_conflicts/2024320335_final.csv")
KINDS = ("count", "capacity", "dimensions", "length", "ounce", "color", "size", "model", "voltage", "power")
WEIGHTS = np.array([1.3, 1.2, 1.4, .55, .6, 1.1, 1., 1.7, 1.4, 1.2], dtype=np.float32)
SENTENCES = re.compile(r"(?<=[.!?])\s+|[\r\n;]+")
OTHER_PRODUCT = re.compile(r"\b(?:my old|previous (?:one|model)|compared (?:to|with)|instead of|"
                           r"replacement for|the other (?:one|model)|other brands?)\b", re.I)
COLOR_NAME = "|".join(sorted(COLORS))
SIZE_NAME = r"extra[ -]small|extra[ -]large|x[ -]small|x[ -]large|xxl|xl|xs|small|medium|large"
MODEL_CODE = re.compile(r"\b([a-z]{2,6})-?(\d{2,7}[a-z]?)\b")
TITLE_COLOR = re.compile(rf"\b({COLOR_NAME})\b")
TITLE_SIZE = re.compile(rf"(?:\bsize\s*[:=-]?\s*|[,(]\s*)({SIZE_NAME})\s*(?=[),;]|$)")
REVIEW_COLOR = re.compile(rf"\b(?:ordered|bought|chose|got|picked|purchased|color\s+is|color\s*:|"
                          rf"in)\s+(?:the\s+|a\s+)?({COLOR_NAME})\b|\b({COLOR_NAME})\s+(?:one|version|variant)\b")
REVIEW_SIZE = re.compile(rf"\b(?:ordered|bought|chose|got|picked|purchased|size\s+is|size)\s+"
                         rf"(?:the\s+|a\s+)?({SIZE_NAME})\b|\b({SIZE_NAME})\s+(?:one|size|version)\b")
VOLTAGE = re.compile(r"\b(\d+(?:\.\d+)?)\s*[- ]?\s*(?:v|volts?)\b")
POWER = re.compile(r"\b(\d+(?:\.\d+)?)\s*[- ]?\s*(?:w|watts?)\b")
NAMED_FIELDS = re.compile(r"^\W*(?:color|size|capacity|dimensions|pack size|item model number|"
                          r"model(?: number)?|voltage|wattage|power)\s*[:=]")


def attribute_values(text, query):
    text = normalize(text)
    result = specifications(text)
    color = (match[0] or match[1] for match in REVIEW_COLOR.findall(text)) if query else TITLE_COLOR.findall(text)
    size = (match[0] or match[1] for match in REVIEW_SIZE.findall(text)) if query else TITLE_SIZE.findall(text)
    result["color"] = {("gray" if value == "grey" else value,) for value in color}
    size_names = {"extralarge": "xl", "xlarge": "xl", "extrasmall": "xs", "xsmall": "xs"}
    normalized_size = [value.replace("-", "").replace(" ", "") for value in size]
    result["size"] = {(size_names.get(value, value),) for value in normalized_size}
    result["model"] = {(prefix, suffix) for prefix, suffix in MODEL_CODE.findall(text)}
    result["voltage"] = {(float(value),) for value in VOLTAGE.findall(text)}
    result["power"] = {(float(value),) for value in POWER.findall(text)}
    return result


def catalog_specs(row):
    result = attribute_values(words(row["title"]), query=False)
    features = row["features"] if isinstance(row["features"], list) else [row["features"]]
    for feature in features:
        text = words(feature)
        if NAMED_FIELDS.match(text.casefold()):
            for kind, values in attribute_values(text, query=False).items():
                if values and not result.get(kind):
                    result[kind] = values
    return result


def same_claim(left, right, kind):
    if kind in ("color", "size", "model"):
        return left == right
    return matches(left, right, kind)


def review_specs(review):
    claims = {}
    for sentence in SENTENCES.split(words(review)):
        if not OTHER_PRODUCT.search(sentence):
            for kind, values in attribute_values(sentence, query=True).items():
                claims.setdefault(kind, set()).update(values)
    return claims


def consensus(reviews):
    """Count independent reviews supporting the best unambiguous value per kind."""
    parsed = [review_specs(review) for review in reviews]
    result = {}
    for kind in KINDS:
        observations = [row[kind] for row in parsed if row.get(kind)]
        if not observations:
            continue
        ranked = []
        for value in sorted(set().union(*observations)):
            votes = sum(any(same_claim(value, other, kind) for other in observation) for observation in observations)
            ranked.append((votes, value))
        count, value = max(ranked)
        if all(score < count or same_claim(value, other, kind) for score, other in ranked):
            result[kind] = value, count
    return result


def signals(items, claims, product_specs):
    """Encode supported or contradicted title claims, with missing values at zero."""
    result = np.zeros((*items.shape, len(KINDS)), dtype=np.int8)
    for i, (candidates, observation) in enumerate(zip(items, claims, strict=True)):
        for j, kind in enumerate(KINDS):
            if kind not in observation:
                continue
            value, votes = observation[kind]
            for k, item in enumerate(candidates):
                comparable = [x for x in product_specs[item].get(kind, ())
                              if len(x) == len(value) and (kind != "model" or x[0] == value[0])]
                if comparable:
                    result[i, k, j] = votes if any(same_claim(value, x, kind) for x in comparable) else -votes
    return result


def comparisons(items, known, anchor, score, claims, catalog_vectors):
    """Collect head-to-head pairs where the review favors one explicit variant."""
    query, replace, incoming, gap, similarity, evidence, votes, explicit, features = [], [], [], [], [], [], [], [], []
    for row, selected in enumerate(anchor):
        specs = claims[row]
        slots = np.flatnonzero(~known[selected])
        if not len(slots) or not (specs < 0).any():
            continue
        lookup = {ident: col for col, ident in enumerate(items[row])}
        inside = np.array([lookup[selected[slot]] for slot in slots])
        outer = ~known[items[row]] & ~np.isin(items[row], selected)
        outside = np.flatnonzero(outer)
        if not len(outside):
            continue
        old, new = specs[inside], specs[outside]
        positive = (new[:, None] > 0) & (old[None] < 0)
        negative = (new[:, None] < 0) & (old[None] > 0)
        proof = positive.any(2) & ~negative.any(2)
        # Missing specifications are neutral. A better baseline candidate may still
        # replace an incumbent that two reviews explicitly contradict.
        unsupported = ~(old > 0).any(1)
        not_contradicted = ~(new < 0).any(1)
        partial = (new[:, None] == 0) & (old[None] <= -2)
        neutral = partial.any(2) & unsupported[None] & not_contradicted[:, None]
        meaningful = proof | neutral
        i, j = np.nonzero(meaningful)
        if not len(i):
            continue
        challenger, incumbent = items[row, outside[i]], selected[slots[j]]
        aligned = (catalog_vectors[challenger]*catalog_vectors[incumbent]).sum(1)
        verified = proof[i,j]
        support = np.where(verified[:, None], positive[i,j]*new[i], partial[i,j]*(-old[j]))
        strength = (WEIGHTS*support).sum(1)
        independent = support.max(1)
        query.extend([row]*len(i))
        replace.extend(slots[j])
        incoming.extend(challenger)
        gap.extend(score[row, outside[i]]-score[row, inside[j]])
        similarity.extend(aligned)
        evidence.extend(strength)
        votes.extend(independent)
        explicit.extend(verified)
        features.append(pair_features(new[i], old[j], aligned))
    columns = 3*len(KINDS)
    x = np.concatenate(features) if features else np.empty((0, columns), dtype=np.float32)
    return (np.asarray(query, dtype=np.int64), np.asarray(replace, dtype=np.int64),
            np.asarray(incoming, dtype=np.int32), np.asarray(gap), np.asarray(similarity),
            np.asarray(evidence), np.asarray(votes), np.asarray(explicit, dtype=bool), x)


def pair_features(left, right, similarity):
    contrast = left.astype(np.float32)-right
    exclusive = np.where(left*right < 0, np.sign(left), 0)
    return np.column_stack((contrast, exclusive, contrast*similarity[:, None]))


def training_pairs(items, gold, known, claims, vectors):
    rows, examples, weights = [], [], []
    correct = items == gold[:, None]
    for i in np.flatnonzero(correct.any(1) & ~known[gold]):
        target = claims[i, correct[i]][0]
        unlike = ((target*claims[i]) < 0).any(1) & ~known[items[i]] & ~correct[i]
        if not unlike.any():
            continue
        negative = np.flatnonzero(unlike)
        similarity = (vectors[items[i, negative]]*vectors[gold[i]]).sum(1)
        keep = np.argsort(-similarity, kind="stable")[:16]
        keep = keep[similarity[keep] >= .60]
        if not len(keep):
            continue
        examples.append(pair_features(target[None], claims[i, negative[keep]], similarity[keep]))
        rows.extend([i]*len(keep))
        weights.extend([1/len(keep)]*len(keep))
    if not examples:
        raise ValueError("No competing variants with comparable specifications in validation")
    return np.asarray(rows), np.vstack(examples), np.asarray(weights)


def fit_pairs(training, train):
    rows, examples, weights = training
    chosen = np.isin(rows, train)
    x, w = examples[chosen], weights[chosen]
    # Each example has a mirrored comparison to keep the direction symmetric.
    return LogisticRegression(C=.15, fit_intercept=False, max_iter=250).fit(
        np.vstack((x, -x)), np.repeat([1, 0], len(x)), sample_weight=np.tile(w, 2))


def rerank(anchor, pairs, min_votes, family, max_gap, probability=None, threshold=0., allow_missing=False):
    query, replace, product, gap, similarity, strength, votes, explicit, _ = pairs
    take = (votes >= min_votes) & (similarity >= family) & (gap >= -max_gap)
    take &= explicit | (allow_missing & (gap >= 0.))
    score = gap + .10*strength
    if probability is not None:
        take &= probability >= threshold
        score = gap + .35*probability
    score = np.where(explicit, score, gap+.04*strength)
    eligible = np.flatnonzero(take)
    result = anchor.copy()
    if not len(eligible):
        return result
    order = eligible[np.lexsort((product[take], -score[take], query[take]))]
    first = order[np.r_[True, query[order][1:] != query[order][:-1]]]
    result[query[first], replace[first]] = product[first]
    return result


def validation_anchors(items, gold):
    with np.load(REFERENCE / "oof_proposals.npz") as saved:
        if not np.array_equal(saved["items"], items) or not np.array_equal(saved["gold"], gold):
            raise ValueError("Reference proposals used a different shortlist")
        for name, known, _, _, anchor, merit in v25_cases(items, gold):
            if name != "cold":
                warm, proposal, pool, ends, base, paired = (saved[name+"_"+key] for key in
                    ("anchor", "candidate", "pool", "ends", "base", "paired"))
                rows, cols, old, new = proposal_indices(warm, proposal, known, pool, ends)
                keep = keep_proposals(old, new, base, paired, .003, .001)
                warm[rows[keep], cols[keep]] = proposal[rows[keep], cols[keep]]
                if not np.array_equal(known[anchor], known[warm]):
                    raise ValueError("The v27 split changed which slots use references")
                anchor = anchor.copy()
                anchor[known[anchor]] = warm[known[anchor]]
            if (anchor == gold[:, None]).any(1).sum() != {"main": 3190, "alternate": 3201, "cold": 2958}[name]:
                raise ValueError(f"Could not reproduce the v27 baseline for {name}")
            yield name, known, anchor, merit


def compare(items, gold, known_fit, claims, vectors):
    folds = list(GroupKFold(4).split(gold, groups=gold))
    training = training_pairs(items, gold, known_fit, claims, vectors)
    print(f"Mined {len(training[0]):,} competing pairs across {len(np.unique(training[0])):,} queries", flush=True)
    models = [fit_pairs(training, train) for train, _ in folds]
    report = {}
    for name, known, anchor, merit in validation_anchors(items, gold):
        before = (anchor == gold[:, None]).any(1)
        pairs = comparisons(items, known, anchor, merit, claims, vectors)
        row, slot, product = pairs[:3]
        probability = np.empty(len(row), dtype=np.float32)
        for (_, held), model in zip(folds, models, strict=True):
            mask = np.isin(row, held)
            if mask.any():
                probability[mask] = model.predict_proba(pairs[-1][mask])[:, 1]
        report[name] = {"v27_hits": int(before.sum()), "pair_queries": len(np.unique(row)),
                        "can_gain": int(np.unique(row[(product == gold[row]) & ~before[row]]).size),
                        "can_lose": int(np.unique(row[(anchor[row, slot] == gold[row])]).size), "trials": {}}
        controls = {}
        for margin in (.06, .12, .15):
            result = cutoff_swap(items, known, anchor, merit, margin, 1)
            controls[str(margin)] = {"delta": int((result == gold[:, None]).any(1).sum()-before.sum()),
                                     "changes": int((result != anchor).any(1).sum())}
        report[name]["score_only"] = controls
        for method, thresholds in (("rule", (0.,)), ("learned", (.55, .65, .75)), ("neutral", (0.,))):
            for vote in (1, 2):
                for family in (.60, .72, .82):
                    for limit in (.05, .15, .30, .50):
                        for threshold in thresholds:
                            result = rerank(anchor, pairs, vote, family, limit,
                                            probability if method == "learned" else None, threshold, method == "neutral")
                            hit = (result == gold[:, None]).any(1)
                            report[name]["trials"][f"{method}/{vote}/{family}/{limit}/{threshold}"] = {
                                "delta": int(hit.sum()-before.sum()), "changes": int((result != anchor).any(1).sum()),
                                "gained": int((hit & ~before).sum()), "lost": int((before & ~hit).sum()),
                                "folds": [int(hit[h].sum()-before[h].sum()) for _, h in folds],
                            }
        summary = report[name].copy()
        summary["trials"] = sorted(summary["trials"].items(), key=lambda t: (-t[1]["delta"], t[1]["lost"]))[:6]
        print(name, summary, flush=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


def load_signals(stage, items, qids, query_rows, catalog):
    path = OUT / f"{stage}_variant_signals.npz"
    if path.exists():
        with np.load(path) as saved:
            if not np.array_equal(items, saved["items"]) or not np.array_equal(qids, saved["qids"]):
                raise ValueError("Spec conflict cache was generated on a different shortlist")
            return saved["signals"]
    titles = [catalog_specs(entry) for entry in catalog]
    claims = [consensus(row["reviews"]) for row in query_rows]
    result = signals(items, claims, titles)
    np.savez_compressed(path, items=items, qids=qids, signals=result)
    print(f"Compared specifications for {len(items):,} queries", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-test", action="store_true")
    parser.add_argument("--votes", type=int, choices=(1, 2), default=2)
    parser.add_argument("--family", type=float, default=.72)
    parser.add_argument("--max-gap", type=float, default=.15)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = records(DATA / "catalog.json")
    ids = np.array([row["item_id"] for row in catalog])
    with np.load(HISTORY / "catalog_vectors.npz") as saved:
        if not np.array_equal(saved["ids"], ids):
            raise ValueError("The catalog order differs from the catalog embeddings")
        vectors = saved["vectors"]
    valid_items, gold, fit = validation_inputs(V04 / "valid_features.npz", DATA / "train_gold.json")
    with np.load(V04 / "valid_features.npz") as saved:
        valid_qids = saved["query_ids"]
        if not np.array_equal(saved["item_ids"], ids):
            raise ValueError("Validation candidate order differs from the catalog")
    known_fit = np.isin(np.arange(len(ids)), fit)
    if not args.export_test or args.threshold is not None:
        labeled = {row["query_id"]: row for row in records(DATA / "train_gold.json")}
        valid_claims = load_signals("valid", valid_items, valid_qids, [labeled[qid] for qid in valid_qids], catalog)
    if args.export_test:
        with np.load(V25 / "test_merit.npz") as saved:
            items, qids, known, merit = (saved[k] for k in ("items", "qids", "known", "merit"))
        query = records(DATA / "test_queries.json")
        if qids.tolist() != [row["query_id"] for row in query]:
            raise ValueError("Test query order differs from v25 scores")
        claims = load_signals("test", items, qids, query, catalog)
        anchor = read_anchors(V27_CSV, qids, ids)
        pairs = comparisons(items, known, anchor, merit, claims, vectors)
        probabilities = None
        if args.threshold is not None and len(pairs[0]):
            training = training_pairs(valid_items, gold, known_fit, valid_claims, vectors)
            model = fit_pairs(training, np.arange(len(gold)))
            probabilities = model.predict_proba(pairs[-1])[:, 1]
        result = rerank(anchor, pairs, args.votes, args.family, args.max_gap, probabilities,
                        args.threshold or 0., args.allow_missing)
        if not np.array_equal(known[result], known[anchor]) or not np.array_equal(result[known[anchor]], anchor[known[anchor]]):
            raise ValueError("An indexed slot was changed")
        SUBMISSION.parent.mkdir(parents=True, exist_ok=True)
        submit(None, SUBMISSION, qids, ids[result])
        check(SUBMISSION, DATA)
        changes = {"queries": len(result), "changed": int((result != anchor).any(1).sum()),
                   "votes": args.votes, "family": args.family, "max_gap": args.max_gap,
                   "threshold": args.threshold, "allow_missing": args.allow_missing}
        (OUT / "prediction_changes.json").write_text(json.dumps(changes, indent=2)+"\n", encoding="utf-8")
        print(changes, flush=True)
        return
    compare(valid_items, gold, known_fit, valid_claims, vectors)


if __name__ == "__main__":
    main()

"""Combine exhaustive v108 retrieval with the v103 candidate portfolio."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import time

from lightgbm import LGBMClassifier, LGBMRanker
import numpy as np
from sklearn.model_selection import GroupKFold

from address_candidate_verifier import OUT as V98, deduplicate
from boundary_posterior import OUT as V72
from competitive_query_ensemble import ranked_probability, scatter
from cross_swap_risk import OUT as V103, positions, scores
from evaluate_late_retrieval import OUT as V108, V110
from expanded_candidate_union import append_errors
from expanded_late_cross import allocate, proposal_sources
from full_slate_address_ranker import OUT as V93, V37, semantic_features
from lexical_matching_eval import PARTITIONS, benchmark
from prepare_long_cross import OUT as V102, save_npz
from retrieval_audit import CUTOFFS, describe, ranks_of, update_experiments


OUT = Path("outputs/v109_late_retrieval_portfolio")
COMMAND = "cache/context-env/Scripts/python.exe -B late_retrieval_portfolio.py"


def rank_hint(pool, source):
    rank = positions(pool, source)
    return np.where(rank > 0, 1./np.sqrt(rank+2.), 0.)


def load_cases(retrieval, enriched=False, expanded_cross=None, restored_cross_only=False, view_matched=False,
               alignment=None):
    gold, qids, validation = benchmark()
    names = ("mapping", "legacy", "retrieval", "early", "late", "address", "semantic")
    paths = (V102 / "mapping.npz", V103 / "swap_predictions.npz", retrieval / "predictions.npz",
             V72 / "predictions.npz", V93 / "predictions.npz", V98 / "predictions.npz", V37)
    cases = {}
    with ExitStack() as stack:
        d = {key: stack.enter_context(np.load(path, allow_pickle=False)) for key, path in zip(names, paths)}
        if any(not np.array_equal(a["qids"], qids) for a in d.values()):
            raise ValueError("Retrieval and ranking caches use different held query orders")
        existing, old, neural, early, late, address, semantic = (d[k] for k in names)
        if not np.array_equal(old["pool"], existing["held_items"]):
            raise ValueError("The v103 logits use another pool")
        raw_cross = scores(V102 / "held_scores.npz", existing)
        retained = validation["retained"]
        neural_rank, coarse, neural_score = (neural[key] for key in ("late", "coarse", "scores"))
        normalized = np.subtract(neural_score, neural_score[:, 79:80])
        title, documents, queries = (semantic[key] for key in ("titles", "documents", "reviews"))
        if expanded_cross:
            supplemental = stack.enter_context(np.load(expanded_cross, allow_pickle=False))
            if not np.array_equal(supplemental["qids"], qids):
                raise ValueError("Supplementary text verification uses different queries")
            verified_items, verified_scores = supplemental["items"], supplemental["scores"]
        if enriched:
            ltr = stack.enter_context(np.load("outputs/v31_lexical_residual/ranker_oof.npz", allow_pickle=False))
            frozen = stack.enter_context(np.load("outputs/v30_evidence_cross_encoder/valid_scores.npz",
                                                  allow_pickle=False))
            wide = stack.enter_context(np.load("outputs/v59_counterfactual_swap/valid_cross.npz",
                                                allow_pickle=False))
            if (not np.array_equal(ltr["qids"], qids) or not np.array_equal(wide["qids"], qids)
                    or not np.array_equal(ltr["pool"], retained) or not np.array_equal(frozen["gold"], gold)
                    or not np.array_equal(frozen["items"], wide["items"])):
                raise ValueError("Broader lexical and text scores are from a different validation slate")
            historic = np.where(wide["mask"], wide["scores"],
                                np.where(frozen["selected"], frozen["scores"], np.nan))
        if view_matched:
            lexical_order = np.argsort(-ltr["lambdarank"], axis=1, kind="stable")
            ranked = np.take_along_axis(retained, lexical_order, axis=1)
            score_items = np.column_stack((existing["held_items"], verified_items))
            score_values = np.column_stack((raw_cross, verified_scores))
        if alignment:
            paired = stack.enter_context(np.load(alignment, allow_pickle=False))
            if not np.array_equal(qids, paired["qids"]):
                raise ValueError("Alignment logits use a different set of queries")
            alignment_items, alignment_scores = paired["items"], paired["scores"]
        for view in PARTITIONS:
            champion = old[f"{view}_v103_cross_swap_v95_relative_gain"]
            p103 = old[f"{view}_probability"]
            previous = np.where(p103 > 0, old["pool"], -1)
            candidates = deduplicate((champion, previous, retained, neural_rank[:, :160], coarse[:, :72]))
            in_old = positions(candidates, previous) > 0
            features = [
                rank_hint(candidates, champion), rank_hint(candidates, existing[f"{view}_v95"]),
                rank_hint(candidates, existing[f"{view}_v89"]), rank_hint(candidates, existing[f"{view}_v68"]),
                rank_hint(candidates, retained), rank_hint(candidates, neural_rank), rank_hint(candidates, coarse),
                scatter(candidates, previous, p103), scatter(candidates, previous, raw_cross, np.nan),
                scatter(candidates, neural_rank, normalized, np.nan),
                scatter(candidates, early[f"{view}_pool"], early[f"{view}_scores"]),
                scatter(candidates, late[f"{view}_expanded_slate_pool"],
                        ranked_probability(late[f"{view}_expanded_slate_scores"], .9)),
                scatter(candidates, address[f"{view}_items"], address[f"{view}_probabilities"]),
                validation[f"{view}_known"][candidates.clip(min=0)], in_old,
            ]
            if enriched:
                features.extend((
                    scatter(candidates, retained, ltr["binary"], np.nan),
                    scatter(candidates, retained, ltr["lambdarank"], np.nan),
                    scatter(candidates, retained, ltr["listwise_softmax"], np.nan),
                    scatter(candidates, frozen["items"], historic, np.nan),
                ))
            if expanded_cross or restored_cross_only:
                if view_matched:
                    first = allocate(previous, proposal_sources(neural_rank, ranked, coarse))
                    next_pool = np.column_stack((previous, first))
                    second = allocate(next_pool, proposal_sources(neural_rank, ranked, coarse, wider=True))
                    requested = np.column_stack((first, second))
                    requested_scores = scatter(requested, score_items, score_values, np.nan)
                    if not np.array_equal(np.isfinite(requested_scores), requested >= 0):
                        raise ValueError("The single-view acquisition requests unscored candidates")
                    old_cross = scatter(candidates, previous, raw_cross, np.nan)
                    recent = scatter(candidates, requested, requested_scores, np.nan)
                else:
                    old_cross = scatter(candidates, existing["held_items"], raw_cross, np.nan)
                    recent = (np.full_like(old_cross, np.nan) if restored_cross_only
                              else scatter(candidates, verified_items, verified_scores, np.nan))
                all_cross = np.where(np.isfinite(old_cross), old_cross, recent)
                usable = np.isfinite(all_cross)
                top = np.where(usable, all_cross, -100.).max(1, keepdims=True)
                features.extend((all_cross, np.where(usable, all_cross-top, np.nan), np.isfinite(recent)))
            if alignment:
                key = f"{view}_items"
                if key in paired:
                    local_items = paired[key]
                    local_scores = scatter(local_items, alignment_items, alignment_scores, -np.inf)
                    if not np.array_equal(np.isfinite(local_scores), local_items >= 0):
                        raise ValueError("Cross-evidence verification is incomplete on a view's requested candidates")
                    evidence = scatter(candidates, local_items, local_scores, -np.inf)
                else:
                    evidence = scatter(candidates, alignment_items, alignment_scores, -np.inf)
                    if not np.array_equal(np.isfinite(evidence), candidates >= 0):
                        raise ValueError("Alignment inference is incomplete on the final candidate slate")
                order = np.argsort(-evidence, axis=1, kind="stable")
                tenth = np.take_along_axis(evidence, order[:, 9:10], axis=1)
                rank = np.argsort(order, axis=1) + 1
                scored = np.isfinite(evidence)
                features.extend((np.where(scored, evidence, np.nan),
                                 np.where(scored, evidence-tenth, np.nan),
                                 np.where(scored, 1./np.sqrt(rank+2.), 0.)))
            semantic_features_set = semantic_features(candidates, queries, documents, title)
            x = np.concatenate((np.stack(features, axis=2, dtype=np.float32), semantic_features_set), axis=2)
            cases[view] = candidates, x, champion, in_old
    return gold, qids, cases


def train(cases, gold, fit, held, lambdarank=False):
    parts, labels, weights, groups = [], [], [], []
    for candidates, x, _, _ in cases.values():
        ids = candidates[fit]
        valid = (ids >= 0) & ~np.isin(ids, gold[held])
        truth = ids == gold[fit, None]
        weight = np.broadcast_to(96./valid.sum(1, keepdims=True).clip(min=1), ids.shape)
        parts.append(x[fit][valid])
        labels.append(truth[valid])
        weights.append(weight[valid])
        counts = valid.sum(1)
        groups.append(counts[counts > 0])
    parameters = dict(n_estimators=180, learning_rate=.041, num_leaves=21, min_child_samples=150,
                      max_bin=105, reg_lambda=18., random_state=109, n_jobs=6, verbosity=-1)
    fit_args = {"sample_weight": np.concatenate(weights)}
    if lambdarank:
        model = LGBMRanker(lambdarank_truncation_level=12, **parameters)
        fit_args["group"] = np.concatenate(groups)
    else:
        model = LGBMClassifier(**parameters)
    return model.fit(np.concatenate(parts), np.concatenate(labels), **fit_args).booster_


def rerank(candidates, p, champion):
    n = len(candidates)
    rows = np.arange(n)
    member = candidates[..., None] == champion[:, None, :]
    own = member.any(2)
    locked = member[:, :, :3].any(2)
    other = (~locked) & (candidates >= 0)
    score = np.where(other, p + .018*own, -np.inf)
    pos = np.argsort(-score, axis=1, kind="stable")[:, :7]
    slate = np.column_stack((champion[:, :3], np.take_along_axis(candidates, pos, 1)))
    full_scores = np.where(candidates >= 0, p + .018*own, -np.inf)
    full = np.take_along_axis(candidates, np.argsort(-full_scores, axis=1, kind="stable")[:, :10], 1)
    guarded = champion.copy()
    mutable = member[:, :, 5:].argmax(1)
    if not member[:, :, 5:].any(1).all():
        raise ValueError("The portfolio is missing a resident of the top ten")
    challenger = np.argmax(np.where((candidates >= 0) & ~own, p, -np.inf), axis=1)
    resident_scores = np.take_along_axis(p, mutable, 1)
    weakest = resident_scores.argmin(1)
    new, old = p[rows, challenger], resident_scores[rows, weakest]
    accept = (~own[rows, challenger]) & (candidates[rows, challenger] >= 0) & (new-old > .012) & (new > 1.4*old)
    idx = rows[accept]
    guarded[idx, 5+weakest[idx]] = candidates[idx, challenger[idx]]
    return {"full_slate": full, "protected_slate": slate, "guarded_swap": guarded}


def extended_ranks(top, posterior_order, gold):
    """Keep the selected ten and rank remaining candidates by the held posterior."""
    tail = np.where((posterior_order[..., None] == top[:, None, :]).any(2), -1, posterior_order)
    match = tail == gold[:, None]
    rank = ((tail >= 0) & (np.cumsum(match, axis=1) == 0)).sum(1) + 11
    head_rank = ranks_of(top, gold)
    return np.where(head_rank <= 10, head_rank, np.where(match.any(1), rank, head_rank))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fine-tuned", action="store_true")
    cross_mode = parser.add_mutually_exclusive_group()
    cross_mode.add_argument("--expanded-cross", type=Path)
    cross_mode.add_argument("--restored-cross-only", action="store_true")
    parser.add_argument("--view-matched", action="store_true")
    parser.add_argument("--alignment", type=Path)
    parser.add_argument("--lambdarank", action="store_true")
    args = parser.parse_args()
    if (args.expanded_cross or args.restored_cross_only) and not args.fine_tuned:
        parser.error("Cross verification requires --fine-tuned")
    if args.view_matched and not args.expanded_cross:
        parser.error("--view-matched needs the v113 verification cache")
    if args.alignment and not args.view_matched:
        parser.error("--alignment needs the view-matched control inputs")
    if args.lambdarank and (not args.view_matched or args.alignment):
        parser.error("--lambdarank requires the unmodified view-matched evidence")
    retrieval, out, version = ((V110, Path("outputs/v111_finetuned_portfolio"), "v111") if args.fine_tuned
                               else (V108, OUT, "v109"))
    command = COMMAND + (" --fine-tuned" if args.fine_tuned else "")
    gpu_measure = {}
    previous = {}
    if args.restored_cross_only:
        out, version = Path("outputs/v114_restored_cross_control"), "v114"
        command += " --restored-cross-only"
    if args.expanded_cross:
        out, version = args.expanded_cross.parent, "v112"
        command += f" --expanded-cross {args.expanded_cross}"
        with np.load(args.expanded_cross, allow_pickle=False) as verification:
            if "experiment" in verification:
                version = verification["experiment"].item()
            gpu_measure = {"gpu": verification["gpu"].item(),
                           "cross_verification_seconds": float(verification["seconds"])}
            if "gpu_peak_allocated_mib" in verification:
                gpu_measure["gpu_peak_allocated_mib"] = verification["gpu_peak_allocated_mib"].item()
    if args.view_matched:
        if version != "v113":
            parser.error("--view-matched needs the v113 verification cache")
        out, version = Path("outputs/v115_view_matched_cross"), "v115"
        command += " --view-matched"
    if args.alignment:
        out = args.alignment.parent
        command += f" --alignment {args.alignment}"
        with np.load(args.alignment, allow_pickle=False) as verified:
            version = verified["experiment"].item()
            gpu_measure.update(alignment_gpu=verified["gpu"].item(),
                               alignment_gpu_peak_allocated_mib=verified["gpu_peak_allocated_mib"].item(),
                               alignment_training_seconds=verified["training_seconds"].item(),
                               alignment_inference_seconds=verified["seconds"].item(),
                               alignment_selected_epoch=verified["epoch"].item(),
                               alignment_development_control=verified["development_base"].item())
    if args.lambdarank:
        out, version = Path("outputs/v118_view_matched_lambdarank"), "v118"
        command += " --lambdarank"
    out.mkdir(parents=True, exist_ok=True)
    gold, qids, cases = load_cases(retrieval, enriched=args.fine_tuned, expanded_cross=args.expanded_cross,
                                   restored_cross_only=args.restored_cross_only, view_matched=args.view_matched,
                                   alignment=args.alignment)
    new_comparison = args.alignment or args.lambdarank
    comparator = "v115" if new_comparison else "v112"
    if version in {"v113", "v114", "v115", "v116", "v118", "v119", "v121"}:
        baseline_out = "v115_view_matched_cross" if new_comparison else "v112_expanded_late_cross"
        baseline_policy = "protected_slate"
        if version == "v121":
            comparator, baseline_out, baseline_policy = "v119", "v119_cross_evidence", "guarded_swap"
        with np.load(Path("outputs") / baseline_out / "predictions.npz", allow_pickle=False) as scored:
            if not np.array_equal(scored["qids"], qids):
                raise ValueError("The wider portfolio comparison uses different queries")
            previous = {view: ranks_of(scored[f"{view}_{comparator}_{baseline_policy}"], gold) <= 10 for view in cases}
    folds = list(GroupKFold(4).split(gold, groups=gold))
    started = time.perf_counter()
    probabilities = {name: np.zeros(case[0].shape, np.float32) for name, case in cases.items()}
    for i, (fit, held) in enumerate(folds, 1):
        model = train(cases, gold, fit, held, lambdarank=args.lambdarank)
        for view, (candidates, x, _, _) in cases.items():
            scoring = x[held]
            p = model.predict(scoring.reshape(-1, scoring.shape[-1]), num_threads=6).reshape(scoring.shape[:2])
            valid = candidates[held] >= 0
            if args.lambdarank:
                p = ranked_probability(np.where(valid, p, -np.inf), .9)
            probabilities[view][held] = np.where(valid, p, 0.)
        print(version, "held product fold", i, "complete", flush=True)
    rows, errors, predictions = [], [], {"qids": qids}
    commit = subprocess.check_output(["git", "log", "-1", "--format=%H", "--", Path(__file__).name],
                                     text=True).strip()
    for view, (candidates, _, anchor, in_old) in cases.items():
        before = ranks_of(anchor, gold)
        possible = (candidates == gold[:, None]).any(1)
        recovered = ((candidates == gold[:, None]) & ~in_old).any(1)
        order = np.argsort(-probabilities[view], axis=1, kind="stable")
        posterior_order = np.take_along_axis(candidates, order, axis=1)
        if args.fine_tuned:
            predictions[f"{view}_pool"] = candidates
            predictions[f"{view}_probability"] = probabilities[view]
        for name, result in rerank(candidates, probabilities[view], anchor).items():
            if any(len(set(r)) != 10 for r in result) or np.any(result < 0):
                raise ValueError("The portfolio produced invalid top-ten results")
            rank = extended_ranks(result, posterior_order, gold)
            key = version + "_" + name
            row = describe(key, rank, 10, before, view, "archived_oof_product_folds", command,
                           candidate_hit=possible)
            row.update({f"r{k}": float((rank <= k).mean()) for k in CUTOFFS if k > 10})
            row.update(mrr=float(np.where(possible, 1/rank, 0.).mean()), **gpu_measure)
            if view in previous:
                win = int(((rank <= 10) & ~previous[view]).sum())
                loss = int(((rank > 10) & previous[view]).sum())
                row.update({f"{comparator}_new_hits": win, f"{comparator}_lost_hits": loss,
                            f"{comparator}_net_hits": win-loss})
            row.update(git_commit=commit, baseline_version="v103", candidate_oracle=float(possible.mean()),
                       candidate_recoveries_outside_v103=int(recovered.sum()),
                       recovered_new_candidates=int(((rank <= 10) & (before > 10) & recovered).sum()),
                       changed_queries=int((result != anchor).any(1).sum()),
                       train_and_score_seconds=time.perf_counter()-started)
            print(view, key, f"{row['r10']:.5f}", "new/lost", row["new_hits"], row["lost_hits"], flush=True)
            predictions[f"{view}_{key}"] = result
            rows.append(row)
            errors.append((key, view, qids, before, rank))
    save_npz(out / "predictions.npz", **predictions)
    (out / "metrics.json").write_text(json.dumps(rows, indent=2)+"\n", encoding="utf-8")
    append_errors(errors)
    update_experiments(rows)


if __name__ == "__main__":
    main()

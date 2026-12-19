"""Test additional exchanges and explicit loss prediction on the v170 slate."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from check_submission import check, recorded_submission
from competitive_query_ensemble import scatter
from cross_encoder_agreement import BENCHMARK, FULL, OFFICIAL, OFFICIAL_SHA, PILOT, V102, V103, VIEWS, candidate_ranks
from expanded_candidate_union import append_errors
from prepare_long_cross import save_npz
from retrieval_audit import describe, ranks_of, update_experiments


ROOT = Path("outputs")
OUT = ROOT / "v171_v172_cross_residual"
PARENT = ROOT / "v170_v103_cross_agreement"
TERMS = ROOT / "v125_term_identity" / "scores.npz"
LANDMARKS = ROOT / "v124_paired_landmark" / "evidence.npz"
DEPTH = 20
TAG = dict(second="v171_strict_second", expected="v172_expected_exchange", guarded="v172_loss_guard",
           absolute="v173_absolute_gain", metadata="v174_metadata_confirmed", worst="v175_worst_head_gain",
           clue="v176_separate_review_clues", clue_oof="v177_review_clue_oof",
           portfolio="v178_metadata_nomination", portfolio_wide="v179_either_metadata_source")
OFFICIAL_AUX_SHA = {
    "anchor": "46966568dcdd4719a2c88d3b18a235df4f3d2ffb39057c77ba2d6b2fe08f415d",
    "landmark": "800cf460cd0f14c5121f64378d1b5afa119f8c1e30e9b39549d9dc688df91e0e",
    "terms": "dbfdf16f558753e90701e037be4c112be9ae3aad7baaef01f681817695a3d871",
}


def load_aligned(qids, *archives):
    if not all(np.array_equal(qids, z["qids"]) for z in archives):
        raise ValueError("Different query IDs in the evidence archives")


def metadata_rankings(pool, probability, auxiliaries):
    _,land,terms=auxiliaries
    if not np.array_equal(pool,land[0]) or not np.array_equal(pool,terms[0]):
        raise ValueError("Metadata evidence and full cross-encoder candidates differ")
    semantic,lexical=land[1],terms[1]
    base=np.where(pool>=0,np.log(probability.clip(1e-30,1.)),-np.inf)
    support=semantic+.5*lexical
    centered=support-np.nanmedian(support,axis=1,keepdims=True)
    return base+semantic,base+np.where(np.isfinite(lexical),centered,0.)


def action_case(base, anchor, known, sources, auxiliaries=(), include_features=True, nominate_metadata=False):
    first, second = sources
    order = [candidate_ranks(items, prob) for items, prob in sources]
    if base.shape != anchor.shape or (base[:, :5] != anchor[:, :5]).any() or np.any(
            (base != anchor).sum(1) > 1):
        raise ValueError("The v170 anchor must differ from v103 by at most one tail slot")
    auxiliary_order, auxiliary_logits = [], ()
    if nominate_metadata:
        auxiliary_logits=metadata_rankings(*second,auxiliaries)
        auxiliary_order=[candidate_ranks(second[0],score) for score in auxiliary_logits]
    metadata_depth=12
    offers = np.full((len(anchor), 2*DEPTH+1+metadata_depth*len(auxiliary_order)), -1, np.int32)
    for i, incumbent in enumerate(anchor):
        pool = dict.fromkeys((*order[0][i, :DEPTH], *order[1][i, :DEPTH], *base[i, 5:][base[i, 5:] != incumbent[5:]],
                              *(p for ranking in auxiliary_order for p in ranking[i,:metadata_depth])))
        present = set(incumbent)
        candidates = [p for p in pool if p >= 0 and p not in present]
        offers[i, :len(candidates)] = candidates
    items = np.column_stack((anchor[:, 5:], offers))
    ranks = [scatter(items, ranked, np.broadcast_to(np.arange(1, ranked.shape[1]+1), ranked.shape),
                     ranked.shape[1]+1) for ranked in order]
    logp = [np.log(scatter(items, pool, probs).clip(1e-8, 1.)) for pool, probs in (first, second)]
    a, b = logp
    diffs = [p[:, 5:, None]-p[:, None, :5] for p in logp]
    weak, mean = np.minimum(*diffs), (diffs[0]+diffs[1])/2
    original_slot = base[:, 5:]
    changed_slot = anchor[:, 5:] != original_slot
    reverting = (offers[:, :, None] == original_slot[:, None, :]) & changed_slot[:, None, :]
    reference = known[offers.clip(min=0)][:,:,None]
    same_status = reference == known[anchor[:, 5:]][:,None,:]
    alive = (offers[:, :, None] >= 0) & same_status & (~changed_slot[:, None, :] | reverting)
    measured = np.isfinite(weak) & (a[:, 5:, None] > np.log(1e-8)) & (b[:, 5:, None] > np.log(1e-8))
    valid = alive & ((measured & (mean >= -np.log(3.))) | reverting)
    strict = (np.maximum(ranks[0][:, 5:], ranks[1][:, 5:]) <= 10)[:, :, None]
    fixed = np.where(valid & strict & ~reverting, weak-np.log(1.5), -np.inf)
    case = dict(base=base, anchor=anchor, known=known, offers=offers, valid=valid, fixed=fixed,
                reverting=reverting, retrieval=order, weak=weak.astype(np.float32), mean=mean.astype(np.float32))
    if nominate_metadata:
        rr=[scatter(items,ranked,np.broadcast_to(np.arange(1,ranked.shape[1]+1),ranked.shape),
                    ranked.shape[1]+1)[:,5:,None] for ranked in auxiliary_order]
        raw=[scatter(items,second[0],p,-30.).clip(-30.,25.) for p in auxiliary_logits]
        log_delta=np.minimum(*(p[:,5:,None]-p[:,None,:5] for p in raw))
        support=np.minimum(*(np.exp(p[:,5:,None]-p.max(1)[:,None,None]) for p in raw))
        # Preserve v170 admissions and accept modest cross-score disagreement only for an independently strong nominee.
        admissible=alive & ~reverting & measured & (mean>=-np.log(2.)) & (weak>=-np.log(3.))
        case["valid"]=admissible
        case["retrieval"]=order+auxiliary_order
        case["alternatives"]={
            "portfolio":np.where(admissible & (np.maximum(*rr)<=10) & (log_delta>=np.log(2.)), support, -np.inf),
            "portfolio_wide":np.where(admissible & (np.minimum(*rr)<=8) & (np.maximum(*rr)<=24)
                                     & (log_delta>=np.log(1.5)), support, -np.inf),
        }
        return case
    if auxiliaries:
        values = list(logp) + [np.log(r) for r in ranks]
        values += [scatter(items, pool, feature, np.nan).clip(lo, hi)
                   for pool, feature, lo, hi in auxiliaries]
        if not include_features:
            common = (np.maximum(ranks[0][:,5:], ranks[1][:,5:]) <= DEPTH)[:,:,None]
            admissible = valid & common & (mean > np.log(1.5)) & (weak > -np.log(1.1))
            joint = np.exp((a+b)/2)
            gain = joint[:,5:,None] - joint[:,None,:5]
            each = [np.exp(p[:,5:,None])-np.exp(p[:,None,:5]) for p in (a,b)]
            term, land = values[-1], values[-2]
            word_delta = term[:,5:,None]-term[:,None,:5]
            landmark_delta = land[:,5:,None]-land[:,None,:5]
            contradicts = (word_delta < -.5) & (landmark_delta < -.25)
            support = np.nan_to_num(np.tanh(word_delta/2)) + np.nan_to_num(np.tanh(landmark_delta))
            case["alternatives"] = {
                "absolute": np.where(admissible, gain, -np.inf),
                "metadata": np.where(admissible & ~contradicts, gain*np.exp(.25*support), -np.inf),
                "worst": np.where(admissible, np.minimum(*each), -np.inf),
            }
            return case
        values[4] = np.log(np.nan_to_num(values[4]).clip(1e-8, 1.))
        slots = np.arange(5, dtype=np.float32)
        broadcast = lambda x: np.broadcast_to(x, valid.shape)
        features = [weak, mean, *diffs, broadcast(slots), broadcast(reference),
                    broadcast(changed_slot.any(1)[:,None,None]), reverting]
        for p in values:
            features.extend((broadcast(p[:,5:,None]), broadcast(p[:,None,:5]), p[:,5:,None]-p[:,None,:5]))
        case["x"] = np.stack(features, axis=-1).astype(np.float32)
    return case


def select(case, merit):
    flat = np.where(case["valid"], merit, -np.inf).reshape(len(merit), -1)
    choice = np.argmax(flat, axis=1)
    row = np.flatnonzero(flat[np.arange(len(flat)), choice] > 0)
    column, slot = np.divmod(choice[row], 5)
    final = case["anchor"].copy()
    final[row, 5+slot] = case["offers"][row, column]
    anchor, known = case["anchor"], case["known"]
    if (final[:, :5] != anchor[:, :5]).any() or np.any(
            known[final[:, 5:]].sum(1) != known[anchor[:, 5:]].sum(1)) or np.any(
            np.diff(np.sort(final, axis=1), axis=1) == 0):
        raise ValueError("The new slate violates the protected candidates or reference slots")
    return final


def train_model(cases, gold, indices):
    xx, yy, ww = [], [], []
    for case in cases:
        x, valid = case["x"][indices], case["valid"][indices]
        labels = np.where(case["offers"][indices,:,None] == gold[indices,None,None], 1,
                          np.where(case["anchor"][indices,None,5:] == gold[indices,None,None], 2, 0))
        xx.append(x[valid])
        yy.append(labels[valid])
        ww.append(np.broadcast_to(1/np.sqrt(np.maximum(1, valid.sum((1,2))))[:,None,None], valid.shape)[valid])
    model = LGBMClassifier(objective="multiclass", num_class=3, n_estimators=130, num_leaves=13, max_depth=4,
                          learning_rate=.045, min_child_samples=100, reg_lambda=14., n_jobs=5,
                          verbosity=-1, random_state=304172, force_col_wise=True)
    model.fit(np.concatenate(xx), np.concatenate(yy), sample_weight=np.concatenate(ww))
    return model.booster_


def predict(model, case, idx):
    valid = case["valid"][idx]
    out = np.zeros((*valid.shape, 3), np.float32)
    if valid.any():
        out[valid] = model.predict(case["x"][idx][valid], num_threads=5)
    return out


def objective(probability, method):
    if method=="expected":
        return probability[...,1]-probability[...,2]
    return probability[...,1]-2*probability[...,2]-.005


def attach_clues(cases, rows, index):
    from catalog_clue_consensus import score

    reviews = [r["reviews"] for r in rows]
    for case in cases:
        products = np.column_stack((case["anchor"][:,5:],case["offers"]))
        values = score(index,reviews,products)
        incoming, outgoing = values[:,5:,None,:], values[:,None,:5,:]
        delta = incoming-outgoing
        lexical = delta[...,1]+.5*delta[...,2]+.3*delta[...,4]
        use = (lexical>.065) & (incoming[...,3]>=2) & (case["mean"]>=.15) & (case["weak"]>=-.22)
        case["clue"] = np.where(case["valid"] & use, lexical, -np.inf)
        case["x"] = np.concatenate((case["x"],delta,np.broadcast_to(incoming,delta.shape),
                                    np.broadcast_to(outgoing,delta.shape)),axis=-1)


def held_cases(stage):
    with (np.load(V102 / "mapping.npz") as mapping, np.load(V103) as old,
          np.load(PARENT / "predictions.npz") as latest, np.load(PILOT) as a, np.load(FULL) as b,
          np.load(BENCHMARK) as benchmark, np.load(LANDMARKS) as landmark, np.load(TERMS) as terms):
        qids, gold = mapping["qids"], mapping["gold"]
        load_aligned(qids, old, latest, a, b, benchmark, landmark, terms)
        if not np.array_equal(gold, benchmark["gold"]):
            raise ValueError("Validation gold differs from the fixed split")
        cases = []
        for view in VIEWS:
            sources = [(z[f"{view}_pool"], z[f"{view}_probability"]) for z in (a,b)]
            aux = () if stage=="fixed" else ((old["pool"],old[f"{view}_probability"],0.,1.),
                                   (landmark[f"{view}_pool"],landmark[view],0.,12.),
                                   (terms[f"{view}_pool"],terms[view],-12.,18.))
            base=old[f"{view}_v103_cross_swap_v95_relative_gain"]
            champion=latest[f"{view}_balanced"]
            cases.append(action_case(base,base if stage in ("absolute","first") else champion,
                                     benchmark[f"{view}_known"].astype(bool),sources,aux,
                                     stage!="absolute",stage=="portfolio"))
            cases[-1]["champion"]=champion
        if stage=="clues":
            from catalog_clue_consensus import catalog_index
            from lexical_residual import validation

            catalog,_,_,rows,expected=validation()
            if not np.array_equal(qids,expected):
                raise ValueError("Clue rows differ from the existing validation split")
            attach_clues(cases,rows,catalog_index(catalog))
        return qids, gold, cases


def evaluate(stage):
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    qids, gold, cases = held_cases(stage)
    methods = {"fixed":("second",),"learned":("expected","guarded"),"absolute":("absolute","metadata","worst"),
               "clues":("clue","clue_oof"),"portfolio":("portfolio","portfolio_wide")}[stage]
    probability = []
    if stage in ("learned","clues"):
        probability = [np.zeros((*case["valid"].shape, 3), np.float32) for case in cases]
        for train, held in GroupKFold(4).split(qids, groups=gold):
            model = train_model(cases, gold, train)
            for case, scores in zip(cases, probability, strict=True):
                scores[held] = predict(model, case, held)
            print("Scored held product fold", len(held), flush=True)
    data, output, errors = [], {}, []
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    for j,(view,case) in enumerate(zip(VIEWS,cases,strict=True)):
        before = ranks_of(case["champion"],gold)
        hit = before<=10
        base_hit = ranks_of(case["base"],gold)<=10
        restores = (case["reverting"] & (case["offers"][:,:,None]==gold[:,None,None])).any((1,2))
        for method in methods:
            if method in ("expected","guarded","clue_oof"):
                merit = objective(probability[j],method)
            elif method=="clue":
                merit = case["clue"]
            else:
                merit = case["fixed"] if stage=="fixed" else case["alternatives"][method]
            final = select(case,merit)
            rank = ranks_of(final,gold)
            action_changed = (final!=case["champion"]).any(1)
            possible = hit | (base_hit if stage=="absolute" else False) | (
                (case["offers"][:,:,None]==gold[:,None,None]) & (
                case["valid"] if method in ("expected","guarded","clue_oof") else np.isfinite(merit)&(merit>0))).any((1,2))
            natural = hit | base_hit | np.logical_or.reduce([(r==gold[:,None]).any(1) for r in case["retrieval"]])
            key = TAG[method]
            command = "cross_encoder_residual.py " + stage
            row = describe(key,rank,10,before,view,
                           "product_grouped_oof" if method in ("expected","guarded","clue_oof") else "fixed",
                           command,time.perf_counter()-started,candidate_hit=natural)
            row.update(baseline_version="v170", baseline_r10=float(hit.mean()), git_commit=commit,
                       oracle=float(natural.mean()), eligible_oracle=float(possible.mean()),
                       eligible_recoveries=int((possible & ~hit).sum()), changed_queries=int(action_changed.sum()),
                       v170_losses_available_to_revert=int((restores & base_hit & ~hit).sum()),
                       v170_losses_reverted=int((restores & base_hit & ~hit & (rank<=10)).sum()),
                       new_vs_v103=int(((rank<=10)&~base_hit).sum()),lost_vs_v103=int(((rank>10)&base_hit).sum()),
                       validation_queries=len(qids),qwen_allowed=False)
            for n in (100,200,300):
                row[f"oracle_r{n}"]=float((hit|base_hit|np.logical_or.reduce(
                    [(r[:,:n]==gold[:,None]).any(1) for r in case["retrieval"]])).mean())
            data.append(row)
            output[f"{view}_{method}"]=final
            errors.append((key,view,qids,before,rank))
            print(key,view,row["r10"],row["new_hits"],row["lost_hits"],row["eligible_recoveries"],flush=True)
    save_npz(OUT / f"{stage}_predictions.npz",qids=qids,**output)
    (OUT / f"{stage}_metrics.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")


def log_results():
    rows, errors = [], []
    with np.load(V102/"mapping.npz") as mapping, np.load(PARENT/"predictions.npz") as base:
        qids,gold=mapping["qids"],mapping["gold"]
        load_aligned(qids,base)
        for source in ("fixed","learned","absolute","clues","portfolio"):
            path = OUT / f"{source}_metrics.json"
            if not path.exists():
                continue
            measured=json.loads(path.read_bytes())
            with np.load(OUT / f"{source}_predictions.npz") as z:
                load_aligned(qids,z)
                for row in measured:
                    view=row["partition"]
                    method=next(m for m,tag in TAG.items() if tag==row["experiment"])
                    errors.append((row["experiment"],view,qids,ranks_of(base[f"{view}_balanced"],gold),
                                   ranks_of(z[f"{view}_{method}"],gold)))
            rows.extend(measured)
    update_experiments(rows)
    append_errors(errors)


def export_qualified():
    from main import records, submit
    from v04_rival_fusion import read_anchors

    qualified = {}
    for stage in ("fixed","learned","absolute","clues","portfolio"):
        stats = json.loads((OUT / f"{stage}_metrics.json").read_bytes())
        for method, tag in TAG.items():
            rows = [r for r in stats if r["experiment"] == tag]
            if len(rows)==2 and min(r["delta_hits"] for r in rows)>=10:
                qualified[method]=(stage, rows)
    if not qualified:
        print("No new policy clears ten net hits against v170 on both views")
        return
    data=Path("data")
    tests=records(data/"test_queries.json")
    catalog=records(data/"catalog.json")
    qids=np.array([r["query_id"] for r in tests])
    ids=np.array([r["item_id"] for r in catalog])
    known=np.isin(ids, [r["item_id"] for r in records(data/"train_gold.json")])
    base, anchor = [], []
    for key, target in (("v103_cross_swap",base),("v170_v103_cross_agreement_balanced",anchor)):
        receipt=recorded_submission(key)
        path=Path(receipt["submission"])
        if hashlib.sha256(path.read_bytes()).hexdigest()!=receipt["sha256"]["submission"]:
            raise ValueError(f"Frozen {key} submission checksum differs")
        target.append(read_anchors(path,qids,ids))
    base,anchor=base[0],anchor[0]
    archives={}
    hashes=OFFICIAL_SHA | OFFICIAL_AUX_SHA
    for tag, expected in hashes.items():
        path=OFFICIAL/f"{tag}.npz"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
                raise ValueError(f"Unexpected official {tag} archive")
        with np.load(path) as z:
            load_aligned(qids,z)
            if tag in ("anchor","v119","v121"):
                archives[tag]=(z["pool"],z["probability"])
            else:
                archives[tag]=(z["test_pool"],z["test"])
    for pool,_ in archives.values():
        if (pool < -1).any() or (pool >= len(ids)).any():
            raise ValueError("The official pool contains a foreign product index")
    values={m:[] for m in qualified}
    models={}
    for stage,method in (("learned","expected"),("clues","clue_oof")):
        if (stage=="learned" and {"expected","guarded"} & qualified.keys()) or method in qualified:
            _,gold,cases=held_cases(stage)
            models[stage]=train_model(cases,gold,np.arange(len(gold)))
            models[stage].save_model(str(OUT/f"{stage}_exchange_model.txt"))
    indices=None
    if {"clue","clue_oof"} & qualified.keys():
        from catalog_clue_consensus import catalog_index

        indices=catalog_index(catalog)
    for start in range(0,len(qids),256):
        batch=slice(start,start+256)
        sources=[tuple(a[batch] for a in archives[tag]) for tag in ("v119","v121")]
        aux=[(*[a[batch] for a in archives[tag]],lo,hi)
             for tag,lo,hi in (("anchor",0.,1.),("landmark",0.,12.),("terms",-12.,18.))]
        for stage in {x[0] for x in qualified.values()}:
            previous=base[batch] if stage=="absolute" else anchor[batch]
            case=action_case(base[batch],previous,known,sources,() if stage=="fixed" else aux,
                             stage!="absolute",stage=="portfolio")
            if stage=="clues":
                attach_clues([case],tests[batch],indices)
            probs=predict(models[stage],case,slice(None)) if stage in models else None
            for method,(current,_) in qualified.items():
                if current!=stage:
                    continue
                if method in ("expected","guarded","clue_oof"):
                    merit=objective(probs,method)
                elif method=="clue":
                    merit=case["clue"]
                else:
                    merit=case["fixed"] if stage=="fixed" else case["alternatives"][method]
                values[method].append(select(case,merit))
    for method,(stage,rows) in qualified.items():
        tag=TAG[method]
        final=np.concatenate(values[method])
        target=Path(f"submission/{tag}/2024320335_final.csv")
        target.parent.mkdir(parents=True,exist_ok=True)
        submit(None,target,qids,ids[final])
        check(target,data)
        release=Path("releases")/tag/"submission_check.json"
        release.parent.mkdir(parents=True,exist_ok=True)
        save_npz(OUT/f"official_{method}.npz",qids=qids,final=final)
        release.write_text(json.dumps(dict(version=tag,submission=target.as_posix(),rows=len(qids),
                            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),anchor="v170",
                            local_r10={r["partition"]:r["r10"] for r in rows},
                            net_hits_vs_v170={r["partition"]:r["delta_hits"] for r in rows},
                            changed_queries=int((anchor!=final).any(1).sum()),qwen_allowed=False,
                            kaggle_public_r10=None,scoring_sha256=hashes),indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("fixed","learned","absolute","clues","portfolio","log","export"))
    stage=parser.parse_args().stage
    if stage=="log":
        log_results()
    elif stage=="export":
        export_qualified()
    else:
        evaluate(stage)

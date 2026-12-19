"""Evaluate one consensus exchange with product-held loss calibration."""

import json
from pathlib import Path
import subprocess
import time

import numpy as np
from sklearn.model_selection import GroupKFold

from evaluate_late_retrieval import V103
from expanded_candidate_union import append_errors
from late_retrieval_portfolio import extended_ranks
from prepare_long_cross import OUT as V102, save_npz
from retrieval_audit import CUTOFFS, changes, describe, ranks_of, update_experiments


OUT = Path('outputs/v122_loss_controlled_consensus')
PILOT = Path('outputs/v119_cross_evidence/predictions.npz')
FULL = Path('outputs/v121_full_cross_evidence/predictions.npz')
COMMAND = 'cache/context-env/Scripts/python.exe -B loss_controlled_consensus.py'


def propose(pool, first, second, anchor):
    member = pool[..., None] == anchor[:, None, :]
    if not (member.sum(1) == 1).all():
        raise ValueError('Missing incumbent or duplicate candidate')
    outside = (pool >= 0) & ~member.any(2)
    lower = np.minimum(first, second)
    upper = np.maximum(first, second)
    candidate = np.where(outside, lower, -1.).argmax(1)
    residents = member[:, :, 5:].argmax(1)
    conservative = np.take_along_axis(upper, residents, 1)
    slot = conservative.argmin(1)
    rows = np.arange(len(pool))
    incoming = pool[rows, candidate]
    strength = np.log(lower[rows, candidate].clip(min=1e-8)) - np.log(conservative[rows, slot].clip(min=1e-8))
    return incoming, slot+5, strength


def evaluate(anchor_name, cases, gold, qids, commit):
    n = len(gold)
    rows = np.arange(n)
    actions, outputs = {}, {}
    for view, case in cases.items():
        anchor = case[anchor_name]
        incoming, slot, strength = propose(case['pool'], case['first'], case['second'], anchor)
        actions[view] = incoming, slot, strength, anchor[rows, slot] == gold
        outputs[view] = anchor.copy()
    calibration = []
    start = time.perf_counter()
    for fit, held in GroupKFold(4).split(gold, groups=gold):
        # Pool both views of each fit product. One full factor of two is held in reserve.
        loss_scores = np.concatenate([strength[fit][loss[fit]] for _, _, strength, loss in actions.values()])
        cutoff = max(0., loss_scores.max(initial=0.)) + np.log(2.)
        calibration.append(float(cutoff))
        for view, (incoming, slot, strength, _) in actions.items():
            chosen = held[strength[held] > cutoff]
            outputs[view][chosen, slot[chosen]] = incoming[chosen]
    metrics, errors = [], []
    name = 'v122_consensus_' + anchor_name
    for view, result in outputs.items():
        case = cases[view]
        if (result < 0).any() or any(len(set(row)) != 10 for row in result):
            raise ValueError('Invalid top ten')
        rank = extended_ranks(result, case['tail'], gold)
        before = ranks_of(case[anchor_name], gold)
        possible = (case['pool'] == gold[:, None]).any(1)
        row = describe(name, rank, 10, before, view, 'product_crossfit_cached_oof', COMMAND, candidate_hit=possible)
        row.update({f'r{k}': float((rank <= k).mean()) for k in CUTOFFS if k > 10})
        for ref in ('v119','v103'):
            comparison = changes(rank, ranks_of(case[ref], gold))
            row.update({f'{ref}_{key}': value for key, value in comparison.items()})
        row.update(baseline_version=anchor_name, git_commit=commit, candidate_oracle=float(possible.mean()),
                   mrr=float(np.where(possible, 1/rank, 0.).mean()),
                   changed_queries=int((result != case[anchor_name]).any(1).sum()),
                   calibration_and_evaluation_seconds=time.perf_counter()-start)
        metrics.append(row)
        errors.append((name, view, qids, before, rank))
        print(name, view, row['r10'], 'new/lost', row['new_hits'], row['lost_hits'], 'changed', row['changed_queries'])
    return metrics, errors, {f'{view}_{name}': out for view, out in outputs.items()}, calibration


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (np.load(V102 / 'mapping.npz') as mapping, np.load(PILOT) as pilot,
          np.load(FULL) as full, np.load(V103) as public):
        qids, gold = mapping['qids'], mapping['gold']
        if not all(np.array_equal(qids, z['qids']) for z in (pilot, full, public)):
            raise ValueError('Query alignment differs')
        cases = {}
        for view in ('main','alternate'):
            pool = pilot[f'{view}_pool']
            if not np.array_equal(pool, full[f'{view}_pool']):
                raise ValueError('Candidate alignment differs')
            first, second = pilot[f'{view}_probability'], full[f'{view}_probability']
            tail = np.take_along_axis(pool, np.argsort(-first, axis=1, kind='stable'), 1)
            cases[view] = dict(pool=pool, first=first, second=second, tail=tail,
                               v119=pilot[f'{view}_v119_guarded_swap'],
                               v103=public[f'{view}_v103_cross_swap_v95_relative_gain'])
    commit = subprocess.check_output(['git','log','-1','--format=%H','--',Path(__file__).name], text=True).strip()
    rows, errors, predictions, cutoffs = [], [], {'qids':qids}, {}
    for ref in ('v119', 'v103'):
        metrics, details, ranks, cutoffs[ref] = evaluate(ref, cases, gold, qids, commit)
        rows.extend(metrics)
        errors.extend(details)
        predictions.update(ranks)
    save_npz(OUT / 'predictions.npz', **predictions)
    (OUT / 'metrics.json').write_text(json.dumps(rows, indent=2)+'\n', encoding='utf-8')
    (OUT / 'calibration.json').write_text(json.dumps(cutoffs, indent=2)+'\n', encoding='utf-8')
    append_errors(errors)
    update_experiments(rows)


if __name__ == '__main__':
    main()

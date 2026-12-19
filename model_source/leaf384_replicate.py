"""Replay both preselected blocks with the frozen leaf384 controls."""
from pathlib import Path
import argparse

import numpy as np
import torch
from scipy.special import log_softmax
from torch import nn
from torch.nn.functional import normalize

import leaf384_choice as prior
from leaf384_complete import BLOCK, read_input
from leaf384_head import ARMS, KEY, LAB
from leaf384_joint import STEM as FIRST_RECEIPT
from leaf384_score import blocks, cache

LABELS = ['joint', 'long', *ARMS, 'mean']
EXPERIMENT = 'leaf384_completed'


def load_heads(frozen, fit, queries, signatures):
    heads = [frozen['review']]
    buyers = torch.tensor(prior.data(fit)[queries])
    for arm in ARMS:
        path = prior.ROOT / f'{KEY}{arm}.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        source_files = (Path('leaf384_head.py'), LAB, prior.P, prior.PRE, prior.PRI,
                        prior.file(2), Path('leaf384_new.py'))
        assert checkpoint['source'] == [prior.sha(path) for path in source_files]
        head = nn.Sequential(nn.Linear(1024, 64, bias=False), nn.Linear(64, 1024, bias=False))
        head.load_state_dict(checkpoint['weights'])
        with torch.inference_mode():
            heads.append(normalize(buyers + head(buyers), dim=2).mean(1).numpy())
        signatures.append(prior.sha(path))
    return heads


def choices(frozen, gallery, features, candidates, before, active, budget, view):
    base = np.where(active, frozen['base'][view], -np.inf)
    scores = [base]
    for buyers in features:
        listing = prior.TAU * prior.measure(buyers, gallery, candidates)
        increment = frozen['w'][view, :, None] * (listing - frozen['evidence'][view])
        scores.append(np.where(active, base + increment, -np.inf))
    # The dummy entry handles lists with no movable seat, matching leaf384_choice.py.
    existing, replacement = (scores[i].copy() for i in (0, 1))
    existing[budget == 0, 0] = 0.
    replacement[budget == 0, 0] = 0.
    average = np.logaddexp(log_softmax(existing, axis=1), log_softmax(replacement, axis=1)) - np.log(2.)
    scores = np.stack([*scores, average])
    picks = prior.choose(before, candidates, budget, scores)
    for row in range(0, len(before), 173):
        single = slice(row, row + 1)
        np.testing.assert_array_equal(
            picks[:, single],
            prior.choose(before[single], candidates[single], budget[single], scores[:, single]),
        )
    return picks


def freeze():
    rows, ids, _, signature = read_input()
    with np.load(BLOCK) as continuation:
        assert continuation['source'].tolist() == signature
        np.testing.assert_array_equal(continuation['rows'], rows)
        np.testing.assert_array_equal(continuation['ids'], np.sort(ids))
        elapsed = float(continuation['seconds'])
        peak = float(continuation['peak'])
    old = np.load(prior.PRI)
    assert prior.sha(prior.PRI) == prior.read(prior.F / 'listing_panel_2_decision.json')['seal']
    frozen = np.load(prior.PRE)
    inputs = np.load(prior.P)
    assert inputs['proof'].tolist() == prior.proof()
    fit, q = prior.partition(2)
    for archive in (old, frozen, inputs):
        np.testing.assert_array_equal(archive['q'], q)
    first = np.load(prior.ROOT / f'{FIRST_RECEIPT}.npz')
    assert prior.sha(prior.ROOT / f'{FIRST_RECEIPT}.npz') == prior.read(prior.F / f'{FIRST_RECEIPT}.json')['seal']
    earlier = np.load(prior.DEC)
    first_rows = np.sort(blocks()[0][0])
    np.testing.assert_array_equal(first['q'], q[first_rows])
    np.testing.assert_array_equal(earlier['q'], first['q'])
    gallery = np.zeros((50000, 1024), dtype=np.float32)
    seen = np.zeros(50000, dtype=bool)
    for path in (cache(0), BLOCK):
        with np.load(path) as feature:
            known = feature['ids']
            assert not seen[known].any()
            gallery[known] = feature['x']
            seen[known] = True
    files = (Path(__file__), cache(0), BLOCK, prior.P, prior.PRE, prior.PRI, LAB)
    source = [prior.sha(path) for path in files]
    heads = load_heads(frozen, fit, q, source)
    p, live, cap = (inputs[name] for name in ('p', 'alive', 'cap'))
    assert seen[p[live]].all()
    lists = np.stack([choices(frozen, gallery, heads, p[k], old['top'][k, -1], live[k], cap[k], k)
                      for k in range(2)])
    np.testing.assert_array_equal(lists[:, :5, first_rows], first['top'])
    np.testing.assert_array_equal(lists[:, [0, 1, 5]][:, :, first_rows], earlier['top'])
    return q, lists, old['top'][:, 0], p, live, source, elapsed, peak


def audit(q, lists, baseline, candidates, valid, seal, elapsed, peak, verify):
    # Ground truth enters only after predictions and provenance have been frozen.
    fit, _ = prior.partition(2)
    gold = prior.design()[0]
    assert not np.isin(gold[q], gold[fit]).any()
    assert not np.isin(np.load(LAB)['target'], gold[q]).any()
    actual = gold[q]
    all_ranks = np.array([[prior.rank(actual, slate) for slate in slates] for slates in lists])
    original_ranks = np.array([prior.rank(actual, slate) for slate in baseline])
    change = (all_ranks <= 10).astype(np.int8) - (all_ranks[:, :1] <= 10)
    assert (np.abs(change).sum(0) <= 1).all()
    first, last = (rows for rows, _ in blocks())
    reports = {'seal': seal, 'queries': len(q), 'original_block': {}, 'remaining_block': {}, 'combined': {}}
    for group, rows in zip(('original_block', 'remaining_block', 'combined'), (first, last, np.arange(len(q)))):
        report = reports[group]
        for i, view in enumerate(('race_main', 'race_alternate')):
            case = {}
            cutoff = (candidates[i] == actual[:, None]) & valid[i]
            ranks = all_ranks[i][:, rows]
            top = lists[i][:, rows]
            for j, label in enumerate(LABELS):
                a = (ranks[j], top[j])
                b = (ranks[0], top[0])
                delta = prior.contrast(a, b)
                delta['r10'] = float((ranks[j] <= 10).mean())
                delta['net_vs_c113'] = int((ranks[j] <= 10).sum() - (original_ranks[i, rows] <= 10).sum())
                diff = change[i, j, rows]
                delta['ci'] = prior.ci(diff)
                case[label] = delta
            assert not np.any(change[i][:, rows][:, ~cutoff[rows].any(1)])
            report[view] = case
            print(group, view, [(name, value['hits'], value['new'], value['lost'], value['net'])
                                for name, value in case.items()], flush=True)
            if group == 'combined':
                label = f'{EXPERIMENT}_{view}'
                prior.register(out=prior.F / f'{label}.json', key=label + '_', scope='train_' + view,
                               tags=LABELS, q=q, ranks=ranks, width=10, notes={'seal': seal, 'result': case},
                               command='python leaf384_complete.py && python leaf384_replicate.py',
                               compute=elapsed, peak=peak, check=verify)
        aggregate = change[:, :, rows].sum(0)
        report['paired_vs_c143'] = {name: prior.ci(aggregate[j]) for j, name in enumerate(LABELS[1:], 1)}
        report['expanded_vs_gold'] = prior.ci(aggregate[LABELS.index('expanded')] - aggregate[LABELS.index('real')])
    path = prior.F / f'{EXPERIMENT}.json'
    if path.exists():
        assert prior.read(path) == reports
    else:
        assert not verify
        prior.record(path, reports)


def run(verify):
    q, lists, baselines, candidates, valid, source, elapsed, peak = freeze()
    path = BLOCK.parent / 'decisions.npz'
    if path.exists():
        with np.load(path) as result:
            assert result['source'].tolist() == source
            np.testing.assert_array_equal(result['query'], q)
            np.testing.assert_array_equal(result['top'], lists)
    else:
        assert not verify
        prior.save(path, query=q, top=lists, source=source, commit=prior.commit())
    audit(q, lists, baselines, candidates, valid, prior.sha(path), elapsed, peak, verify)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    torch.set_num_threads(2)
    with prior.threadpool_limits(2):
        run(parser.parse_args().verify)

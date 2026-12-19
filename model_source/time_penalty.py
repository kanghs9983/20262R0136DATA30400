"""Predict review periods from catalog information and penalize clear date mismatches."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.preprocessing import normalize

from check_submission import check
from cross_swap_risk import scores, standardized
from endpoint_trial import F, task, rank, ci, contrast, read, record
from leaf384_data import CAT, L, ROOT, commit, design, partition, save, sha, threadpool_limits, verified
from main import submit
from support_result import describe, log_errors, update_experiments
from verify_marginal import ledger
from filelock import FileLock

DATA = Path('data')
V103 = Path('outputs/v103_cross_swap')
V102 = Path('outputs/v102_long_cross')
RELEASE = Path('releases/v103/submission_check.json')
FORECAST = ROOT / 'calendar_prediction.npz'
DECISION = ROOT / 'calendar_v103_decision.npz'
REPORT = F / 'calendar_v103.json'
VIEWS = ('main', 'alternate')
ARMS = ('constant', 'permuted', 'catalog')
VERSION = 'v103_catalog_period'
COMMAND = 'python time_penalty.py'

def records(name):
    return json.loads((DATA / name).read_text(encoding='utf-8-sig'))

def dates(rows):
    ts = np.array([[review['timestamp'] for review in row['reviews']] for row in rows], dtype=np.float64)
    assert ts.shape == (len(rows), 5) and np.isfinite(ts).all() and (ts > 0).all()
    return np.median(ts, axis=1) / 86_400_000.

def nearest(docs, donors):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    docs = torch.tensor(docs, device=device)
    source = torch.tensor(donors, dtype=torch.long, device=device)
    bank = docs[source].T
    indices, values = [], []
    same = torch.full((len(docs),), -1, dtype=torch.long, device=device)
    same[source] = torch.arange(len(donors), device=device)
    for start in range(0, len(docs), 384):
        x = docs[start:start + 384] @ bank
        known = same[start:start + len(x)]
        row = torch.where(known >= 0)[0]
        x[row, known[row]] = -torch.inf
        value, index = x.topk(32, dim=1)
        indices.append(index.cpu().numpy())
        values.append(value.cpu().numpy())
    return np.concatenate(indices), np.concatenate(values)

def intervals(targets, near, sim):
    value = targets[near]
    order = np.argsort(value, axis=1, kind='stable')
    seq = np.take_along_axis(value, order, axis=1)
    weight = np.exp((sim - sim[:, :1]) / 0.05)
    cum = np.take_along_axis(weight, order, axis=1).cumsum(axis=1)
    def quantile(p):
        col = (cum < cum[:, -1:] * p).sum(1)
        return seq[np.arange(len(col)), col]
    return np.column_stack([quantile(0.10), quantile(0.50), quantile(0.90)])

def penalty(query_dates, items, bands, width):
    # All dates are numeric days since epoch. Missing candidates have zero effect.
    range_ = bands[items.clip(min=0)]
    offset = np.maximum(range_[:, :, 0] - query_dates[:, None], query_dates[:, None] - range_[:, :, 2])
    distance = np.maximum(offset - width, 0.)
    spread = np.maximum(90., (range_[:, :, 2] - range_[:, :, 0]) / 2)
    return np.where(items >= 0, np.log1p(distance / spread), 0.)

def slope(panel, calendar, examples, width):
    x = []
    targets = []
    z = []
    for i in range(2):
        support = panel['y'][i].any(1)
        p = panel['items'][i][support]
        s = panel['logits'][i][support]
        x.append(penalty(examples[support], p, calendar, width))
        targets.append(panel['y'][i][support].argmax(1))
        z.append(standardized(s, np.ones_like(s, dtype=bool)).astype(np.float64))
    a, ref, score = (np.concatenate(t) for t in (x, targets, z))
    row = np.arange(len(a))
    def loss(weight):
        probability = score - weight * a
        return float((logsumexp(probability, axis=1) - probability[row, ref]).sum() + weight ** 2)
    opt = minimize_scalar(loss, method='bounded', bounds=(0, 12))
    assert opt.success
    coeff = float(opt.x) if opt.fun < loss(0.) else 0.
    return coeff, loss(0.) - loss(coeff)

def fit():
    sig = [sha(path) for path in (Path(__file__), CAT, DATA / 'train_gold.json', DATA / 'catalog.json')]
    if FORECAST.exists():
        assert np.load(FORECAST)['source'].tolist() == sig
        return
    elapsed = time.perf_counter()
    verified()
    fit_ids, cal_ids = partition(2)
    y = design()[0]
    train = {r['query_id']: r for r in records('train_gold.json')}
    cat = records('catalog.json')
    names = np.load(L / 'layout.npz')['qids']
    selected = [train[key] for key in names[np.r_[fit_ids, cal_ids]]]
    assert all(ex['item_id'] == cat[j]['item_id'] for ex, j in zip(selected, y[np.r_[fit_ids, cal_ids]]))
    training, calibration = np.split(dates(selected), [len(fit_ids)])
    data = normalize(np.load(CAT).astype('f').mean(1))
    near, sim = nearest(data, y[fit_ids])
    null = np.random.default_rng(304151).permutation(training)
    predictions = [
        np.broadcast_to(np.quantile(training, [.10, .50, .90]), (50000, 3)).copy(),
        intervals(null, near, sim), intervals(training, near, sim),
    ]
    ds = task(2)
    np.testing.assert_array_equal(ds['q'], cal_ids)
    calibration_keys = y[cal_ids]
    width, weight, gain = [], [], []
    for label, grid in zip(ARMS, predictions):
        c = grid[calibration_keys]
        mismatch = np.maximum(c[:, 0] - calibration, calibration - c[:, 2])
        w = max(0., float(np.quantile(mismatch, .90, method='higher')))
        beta, log_gain = slope(ds, grid, calibration, w)
        width.append(w)
        weight.append(beta)
        gain.append(log_gain)
        print(label, 'median error days', round(float(np.median(abs(c[:,1] - calibration)))),
              'expansion', round(w), 'penalty', round(beta, 4), 'log gain', round(log_gain, 3), flush=True)
    save(FORECAST, bands=np.stack(predictions), widths=width, weights=weight, gains=gain, source=sig,
         seconds=time.perf_counter() - elapsed, commit=commit())

def substitute(incumbent, items, raw, query_dates, calendar, widths, coeff):
    valid = items >= 0
    score = standardized(raw, valid)
    selected = (items[:, :, None] == incumbent[:, None, :]).any(2)
    last = items == incumbent[:, -1:]
    assert (last.sum(1) == 1).all()
    old = np.where(last, score, -np.inf).max(1)
    # Do not promote an outsider solely because its content score already exceeded the old slot.
    deficit = np.minimum(score - old[:, None], 0.)
    output = [incumbent]
    for grid, slack, beta in zip(calendar, widths, coeff):
        far = penalty(query_dates, items, grid, slack)
        former = np.where(last, far, 0.).sum(1)
        advantage = beta * (former[:, None] - far)
        action = np.where(valid & ~selected, deficit + advantage, -np.inf)
        candidate = action.argmax(1)
        insert = action[np.arange(len(candidate)), candidate] > 0
        proposed = incumbent.copy()
        proposed[insert, -1] = items[np.flatnonzero(insert), candidate[insert]]
        assert np.all(np.diff(np.sort(proposed, axis=1), axis=1) > 0)
        assert np.array_equal(proposed[:, :9], incumbent[:, :9])
        output.append(proposed)
    return np.stack(output)

def anchors():
    cfg = read(RELEASE)
    assert sha(Path(cfg['submission'])) == cfg['sha256']
    for name in ('cross_encoder', 'ranker'):
        check = cfg[name]
        assert sha(Path(check['path'])) == check['sha256']
    for version in ('v401_overlap', 'v649_protected_origin'):
        obj = read(Path('releases', version, 'submission_check.json'))
        assert sha(Path(obj['submission'])) == obj['sha256']['submission']
    return cfg

def evaluate(verify):
    anchors()
    layout = np.load(L / 'layout.npz')
    hold = layout['qids'][-4000:]
    lookup = {r['query_id']: r for r in records('train_gold.json')}
    when = dates([lookup[identifier] for identifier in hold])
    path = V103 / 'swap_predictions.npz'
    old = np.load(path)
    mapping = dict(np.load(V102 / 'mapping.npz'))
    assert np.array_equal(hold, mapping['qids']) and np.array_equal(hold, old['qids'])
    p = old['pool']
    assert np.array_equal(p, mapping['held_items'])
    raw = scores(V102 / 'held_scores.npz', mapping)
    model = np.load(FORECAST)
    result = []
    for view in VIEWS:
        before = old[f'{view}_v103_cross_swap_v95_relative_gain']
        result.append(substitute(before, p, raw, when, model['bands'], model['widths'], model['weights']))
    result = np.stack(result)
    proof = [sha(f) for f in (Path(__file__), FORECAST, path, V102 / 'held_scores.npz', RELEASE)]
    if DECISION.exists():
        prev = np.load(DECISION)
        np.testing.assert_array_equal(prev['top'], result)
        assert prev['source'].tolist() == proof
    else:
        assert not verify
        save(DECISION, top=result, source=proof, commit=commit())

    g = layout['gold'][-4000:]
    np.testing.assert_array_equal(g, mapping['gold'])
    details = {'scope': '4000 fixed queries, paired; v103 as base', 'seal': sha(DECISION)}
    expected = {}
    entries = []
    errors = {}
    for i, view in enumerate(VIEWS):
        top = result[i]
        r = np.stack([rank(g, row) for row in top])
        scope = {}
        for j, arm in enumerate(('existing', *ARMS)):
            summary = contrast((r[j], top[j]), (r[0], top[0]))
            summary['r10'] = float((r[j] <= 10).mean())
            summary['ci'] = ci((r[j] <= 10).astype(int) - (r[0] <= 10))
            scope[arm] = summary
            key = 'calendar103_' + arm
            entry = describe(key, r[j], 10, r[0], view, 'date penalty, immutable v103 support',
                             COMMAND, float(model['seconds']))
            entry.update(validation_queries=len(g), baseline_version='v103_cross_swap',
                         git_commit=str(np.load(DECISION)['commit']))
            entries.append(entry)
            errors.setdefault(key, []).append((view, hold, r[0], r[j]))
            expected[key, view] = (r[0] <= 10, r[j] <= 10, hold)
        print(view, [(k, s['hits'], s['new'], s['lost'], s['net']) for k, s in scope.items()], flush=True)
        details[view] = scope
    with FileLock(str(L.parent / 'v405_comparisons/paired.lock')):
        if REPORT.exists():
            assert read(REPORT) == details
        else:
            assert not verify
            update_experiments(entries)
            for name, rows in errors.items():
                log_errors(name, rows)
            record(REPORT, details)
    if verify:
        ledger(expected, (b'calendar103_',))
    return details

def export(details):
    eligible = all(details[view]['catalog']['net'] > 0 for view in VIEWS)
    if not eligible:
        print('catalog period does not improve both views', flush=True)
        return
    cfg = anchors()
    official = V103 / 'official'
    old = np.load(official / 'submission_predictions.npz')
    raw = np.load(official / 'test_long_scores.npz')
    pool = np.load(official / 'test_slates.npz')
    tests = records('test_queries.json')
    ids = np.array([r['query_id'] for r in tests])
    for source in (old, raw, pool):
        np.testing.assert_array_equal(source['qids'], ids)
    p = pool['pool']
    np.testing.assert_array_equal(raw['items'], p)
    assert np.array_equal(np.isfinite(raw['scores']), p >= 0)
    items = np.array([row['item_id'] for row in records('catalog.json')])
    from v04_rival_fusion import read_anchors
    np.testing.assert_array_equal(old['top10'], read_anchors(Path(cfg['submission']), ids, items))
    model = np.load(FORECAST)
    revised = substitute(old['top10'], p, raw['scores'], dates(tests), model['bands'][-1:],
                         model['widths'][-1:], model['weights'][-1:])[-1]
    target = Path('submission') / VERSION / Path(cfg['submission']).name
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix('.pending')
    submit(None, temp, ids.tolist(), items[revised].tolist())
    check(temp, DATA)
    if target.exists():
        assert sha(target) == sha(temp)
        temp.unlink()
    else:
        temp.rename(target)
    note = dict(submission=target.as_posix(), rows=len(ids), sha256=sha(target), baseline=cfg['version'],
                validation={v:details[v]['catalog'] for v in VIEWS}, historical_v649_score=None,
                changes=int((old['top10'] != revised).any(1).sum()), git_commit=commit(), uploaded=False)
    receipt_path = Path('releases') / VERSION / 'submission_check.json'
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    if receipt_path.exists():
        assert read(receipt_path) == note
    else:
        record(receipt_path, note)
    print('CSV', target.as_posix(), note['changes'], flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(3):
        with FileLock(str(FORECAST) + '.lock', timeout=120):
            fit()
            out = evaluate(args.verify)
            if args.export:
                export(out)

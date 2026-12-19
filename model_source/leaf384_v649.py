"""Check the exact C150 expanded E5 evidence against preserved v649 decisions."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from dual_archive_offer import tokens
from historic_audit import A, B, R, F, V, read, record, ci, describe, ledger, rank
from historic_audit import log_errors, update_experiments
import leaf384_choice as c150
import leaf384_export as e5
from leaf384_data import read as individual_training, verified
from leaf384_score import embed, batch
from leaf384_train import CK, setup, vectors

DIR = c150.ROOT / 'leaf384_completion' / 'v649_comparison'
RESULT = DIR / 'frozen.npz'
REPORT = F / 'leaf384_v649.json'
NAME = 'v649_leaf384_comparison'
COMMAND = 'python leaf384_v649.py'


def menus(final, items, score, known):
    current = (items[:, :, None] == final[:, None, :]).any(2)
    locality = np.where(known, 2, np.where(current, 0, 1))
    indices = np.lexsort((-score, locality), axis=1)[:, :14]
    actual = (current & ~known).sum(1)
    allowed = np.take_along_axis(~known, indices, axis=1)
    live = (np.arange(len(indices[0])) < actual[:, None] + 4) & allowed & (actual[:, None] > 0)
    pool = np.take_along_axis(items, indices, axis=1)
    # Reassign only the original sorted gaps within the selected support.
    initial = np.where(live, np.take_along_axis(score, indices, axis=1), -np.inf)
    price = -np.sort(-initial, axis=1)
    return pool, price, live, actual


def decide(old, pool, price, live, seats, move):
    row, col, ix = np.where((old[:, :, None] == pool[:, None, :]) & live[:, None, :])
    assert np.array_equal(np.bincount(row, minlength=len(old)), seats)
    assert (ix < seats[row]).all()
    scored = np.where(live, price + move, -np.inf)
    order = np.argsort(-scored, axis=1, kind='stable')
    new = old.copy()
    new[row, col] = pool[row, order[row, ix]]
    assert (np.diff(np.sort(new, axis=1), axis=1) > 0).all()
    return new


def archive():
    baseline = np.load(B)
    witness = np.load(R / 'v257_local_index/witness.npz')
    receipt = read(A / 'complete.json')
    paths = []
    packs = []
    for view in V:
        path = A / (view + '.npz')
        assert c150.sha(path) == receipt[view]['sha256']
        a = np.load(path)
        final, items, known, score = (a[k] for k in ('final', 'p', 'known', 'post'))
        assert np.array_equal(final, baseline[view])
        assert np.array_equal(witness[view + '_reference'][items], known)
        assert np.isfinite(score).all() and items.shape == score.shape == (4000, 300)
        pool, price, live, seats = menus(final, items, score, known)
        unchanged = decide(final, pool, price, live, seats, np.zeros(price.shape))
        np.testing.assert_array_equal(unchanged, final)
        packs.append((final, pool, price, live, seats, witness[view+'_reference']))
        paths.append(path)
    return packs, paths


@torch.inference_mode()
def buyers():
    x = vectors('individual', 24000)[4000:]
    inputs, repair = tokens()
    if len(repair):
        net = setup()
        probe = np.setdiff1d(np.arange(len(x)), repair)[:8]
        replay = embed(net, batch(inputs, probe), False).cpu().numpy()
        assert (replay * x[probe]).sum(1).min() > .9999
        for start in range(0, len(repair), 16):
            indices = repair[start:start + 16]
            x[indices] = embed(net, batch(inputs, indices), False).cpu().numpy()
        del net
        torch.cuda.empty_cache()
    fit, _ = e5.partition(2)
    x -= individual_training()[0][fit].mean((0, 1))
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1.e-7)
    return x.reshape(-1, 5, 1024)


def freeze(verify):
    start = time.perf_counter()
    e5.release.anchors()
    verified()
    groups, paths = archive()
    sig = [c150.sha(x) for x in (Path(__file__), CK, c150.PRE, c150.file(2), c150.P,
                                 c150.ROOT / (e5.KEY + 'expanded.pt'), B, *paths)]
    if RESULT.exists() and not verify:
        assert np.load(RESULT)['source'].tolist() == sig
        return
    needed = np.unique(np.concatenate([pool[live] for _,pool,_,live,_,_ in groups]))
    print('active listing union', len(needed), 'movable queries',
          [int((group[4] > 0).sum()) for group in groups], flush=True)
    with e5.complete.original.FileLock(str(e5.complete.original.ROOTX / 'runner.lock'), timeout=180):
        long = e5.gallery(needed)
        x = buyers()
    short = np.load(c150.file(2))['v']
    alpha = float(np.median(np.load(c150.PRE)['w']))
    assert alpha > 0
    expanded = e5.load_heads(x)[1]
    basic = x.mean(1)
    result = []
    for final,pool,price,live,seats,reference in groups:
        base = c150.measure(basic, short, pool)
        learned = c150.measure(expanded, long, pool)
        move = (c150.TAU * alpha) * (learned - base)
        out = decide(final, pool, price, live, seats, move)
        assert np.array_equal(out[reference[final]], final[reference[final]])
        assert np.array_equal(reference[out], reference[final])
        for j in range(0, len(out), 131):
            s = slice(j, j + 1)
            np.testing.assert_array_equal(out[s], decide(final[s], pool[s], price[s], live[s], seats[s], move[s]))
        result.append(out)
    predicted = np.stack(result)
    if RESULT.exists():
        z = np.load(RESULT)
        assert z['source'].tolist() == sig
        np.testing.assert_array_equal(predicted, z['top'])
    else:
        assert not verify
        DIR.mkdir(parents=True, exist_ok=True)
        c150.save(RESULT, source=sig, top=predicted, coefficient=alpha,
                  seconds=time.perf_counter() - start, commit=c150.commit())
    print('sealed paired decisions, positive E5 coefficient', round(alpha, 6), flush=True)


def audit(verify):
    z = np.load(RESULT)
    layout = np.load(R / 'v257_local_index/layout.npz')
    ids = layout['qids'][-4000:]
    g = layout['gold']
    gold = g[-4000:]
    fit, cal = e5.partition(2)
    assert not np.isin(gold, g[np.r_[fit, cal]]).any()
    from leaf384_head import LAB
    assert not np.isin(gold, np.load(LAB)['target']).any()
    base = np.load(B)
    rows, errors, expected, changes = [], [], {}, []
    report = {'seal': c150.sha(RESULT), 'scope': 'frozen v649 archival decisions; no test data'}
    for view, top, baseline_hits in zip(V, z['top'], [3472, 3436]):
        original = base[view]
        before = rank(gold, original)
        after = rank(gold, top)
        assert (before <= 10).sum() == baseline_hits
        hit = after <= 10
        previous = before <= 10
        new, lost = hit & ~previous, previous & ~hit
        change = hit.astype(int) - previous
        a = np.load(A / (view + '.npz'))
        pos = rank(gold, np.take_along_axis(a['p'], np.argsort(-a['post'], axis=1, kind='stable'), axis=1))
        counts = []
        for lower, upper in zip([0, 10, 20, 50, 300], [10, 20, 50, 300, 10000000000]):
            category = (pos > lower) & (pos <= upper)
            counts.append([int((m & category).sum()) for m in (~previous, new, lost)])
        details = dict(base=baseline_hits, hits=int(hit.sum()), r10=float(hit.mean()), new=int(new.sum()),
                       lost=int(lost.sum()), net=int(change.sum()), ci=ci(change), original_post_band=counts,
                       edits=int((original != top).any(1).sum()))
        print(view, details, flush=True)
        report[view] = details
        row = describe(NAME, after, 10, before, view, 'same held 4000, archive sensitivity', COMMAND,
                       float(z['seconds']), candidate_hit=(a['p'] == gold[:, None]).any(1) | previous)
        row.update(validation_queries=4000, baseline_version='v649_protected_origin',
                   git_commit=str(z['commit']), changed_queries=details['edits'])
        rows.append(row)
        errors.append((view, ids, before, after))
        expected[NAME, view] = previous, hit, ids
        changes.append(change)
    report['paired_ci'] = ci(np.mean(changes, axis=0))
    print('paired mean interval', report['paired_ci'], flush=True)
    with e5.complete.original.FileLock(str(R/'v405_comparisons/paired.lock')):
        if REPORT.exists():
            assert read(REPORT) == report
        else:
            assert not verify
            update_experiments(rows)
            log_errors(NAME, errors)
            record(REPORT, report)
    if verify:
        ledger(expected, (NAME.encode(),))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    with c150.threadpool_limits(2):
        freeze(args.verify)
        audit(args.verify)

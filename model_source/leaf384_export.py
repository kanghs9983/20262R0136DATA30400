"""Transfer the two replicated long-window E5 variants to verified v103 slates."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize as unit

import leaf384_complete as complete
import leaf384_choice as local
from leaf384_data import OFF, events, partition, read as training_buyers
from leaf384_head import KEY
from leaf384_score import cache as batch_file
from leaf384_train import CK, setup, load, vectors, key
import time_penalty as release

ROOT = complete.DIRECTORY / 'v103'
MODES = ('real', 'expanded')
VIEWS = release.VIEWS


def candidates(pool, raw, old, buyer, short):
    z = release.standardized(raw, pool >= 0)
    outside = (pool >= 0) & ~(pool[:, :, None] == old[:, None, :]).any(2)
    last = pool == old[:, -1:]
    assert (last.sum(1) == 1).all()
    baseline = np.where(last, z, -np.inf).max(1)
    margin = z - baseline[:, None]
    allowed = outside & (margin >= -1.)
    signal = local.measure(buyer, short, pool.clip(min=0))
    order = np.argsort(-np.where(allowed, signal, -np.inf), axis=1, kind='stable')[:, :2]
    ix = np.take_along_axis(pool, order, axis=1)
    keep = np.take_along_axis(allowed, order, axis=1)
    return np.where(keep, ix, -1), np.minimum(np.take_along_axis(margin, order, axis=1), 0.)


def load_heads(queries):
    transformed = []
    x = torch.from_numpy(queries)
    for mode in MODES:
        state = torch.load(local.ROOT / f'{KEY}{mode}.pt', weights_only=True, map_location='cpu')
        layer = nn.Sequential(nn.Linear(1024, 64, bias=False), nn.Linear(64, 1024, bias=False))
        layer.load_state_dict(state['weights'])
        with torch.inference_mode():
            y = [unit(t + layer(t), dim=2).mean(1).numpy() for t in x.split(512)]
        transformed.append(np.concatenate(y))
    return transformed


def inputs(test, short):
    if test:
        official = release.V103 / 'official'
        before = np.load(official / 'submission_predictions.npz')
        raw = np.load(official / 'test_long_scores.npz')
        in_e5 = np.load(OFF / 'inputs.npz')
        ids = before['qids']
        np.testing.assert_array_equal(ids, raw['qids'])
        np.testing.assert_array_equal(ids, in_e5['qids'])
        np.testing.assert_array_equal(raw['items'], np.load(official / 'test_slates.npz')['pool'])
        np.testing.assert_array_equal(ids, [x['query_id'] for x in release.records('test_queries.json')])
        queries = events('individual', len(ids) * 5).reshape(-1, 5, 1024)
        views = [before['top10']]
        pool, scores = (raw[k] for k in ('items', 'scores'))
    else:
        before = np.load(release.V103 / 'swap_predictions.npz')
        mapping = dict(np.load(release.V102 / 'mapping.npz'))
        ids = np.load(release.L / 'layout.npz')['qids'][-4000:]
        np.testing.assert_array_equal(before['qids'], ids)
        np.testing.assert_array_equal(mapping['qids'], ids)
        np.testing.assert_array_equal(mapping['held_items'], before['pool'])
        queries = vectors('individual', 24000)[4000:].reshape(-1, 5, 1024)
        pool = mapping['held_items']
        scores = release.scores(release.V102 / 'held_scores.npz', mapping)
        views = [before[f'{v}_v103_cross_swap_v95_relative_gain'] for v in VIEWS]
    assert np.array_equal(np.isfinite(scores), pool >= 0)
    fit, _ = partition(2)
    queries -= training_buyers()[0][fit].mean((0, 1))
    queries /= np.linalg.norm(queries, axis=2, keepdims=True).clip(1.e-7)
    buyer = queries.mean(1)
    menus = [candidates(pool, scores, old, buyer, short) for old in views]
    ids_needed = np.unique(np.concatenate([np.r_[a.ravel(), b[:, -1]] for (a, _), b in zip(menus, views)]))
    return ids, views, menus, buyer, load_heads(queries), ids_needed[ids_needed >= 0]


@torch.inference_mode()
def gallery(required):
    values = np.zeros((50000, 1024), dtype='f')
    present = np.zeros(50000, dtype=bool)
    with np.load(batch_file(0)) as z:
        assert z['source'].tolist() == complete.original.source()
        values[z['ids']] = z['x']
        present[z['ids']] = True
    _, _, _, proof = complete.read_input()
    with np.load(complete.BLOCK) as z:
        assert z['source'].tolist() == proof and not present[z['ids']].any()
        values[z['ids']] = z['x']
        present[z['ids']] = True

    tokens = np.load(complete.original.TOK)['tokens']
    sizes = np.count_nonzero(tokens, axis=1)
    missing = np.flatnonzero(~present)
    # Use a universal shard order so official scoring can reuse all completed local work.
    ordered = missing[np.argsort(sizes[missing], kind='stable')]
    src = [complete.original.sha(Path(__file__)), *key(), complete.original.sha(CK)]
    folder = ROOT / 'listings'
    folder.mkdir(parents=True, exist_ok=True)
    for shard in sorted(folder.glob('*.npz')):
        with np.load(shard) as archive:
            assert archive['source'].tolist() == src
            ids = archive['ids']
            assert not present[ids].any()
            values[ids] = archive['x']
            present[ids] = True
    want = np.zeros(50000, dtype=bool)
    want[required] = True
    want &= ~present
    selected = ordered[want[ordered]]
    state = torch.load(CK, weights_only=True, map_location='cpu')
    assert state['sig'] == key() and state['done'] == 192
    net = center = None
    n = 0
    for start in range(0, len(ordered), 640):
        ids = ordered[start:start + 640]
        ids = ids[want[ids]]
        if not len(ids):
            continue
        # Each shard is keyed by the exact catalog row sequence, including overlap due to resume.
        import hashlib
        identifier = hashlib.sha256(ids.tobytes()).hexdigest()[:20]
        path = folder / f'{start:05}_{identifier}.npz'
        if not path.exists():
            if net is None:
                net = setup()
                load(net, state['state'])
                center = torch.tensor(vectors('passage', 50000), device='cuda').mean(0)
            batches = []
            for b in np.array_split(ids, 2):
                if len(b):
                    complete.original.pause()
                    batches.append(complete.replay_group(net, tokens, center, b))
            local.save(path, ids=ids, x=np.concatenate(batches), source=src)
        with np.load(path) as z:
            assert z['source'].tolist() == src
            np.testing.assert_array_equal(z['ids'], ids)
            values[ids] = z['x']
            present[ids] = True
        n += len(ids)
        print('additional 384-token listings', n, len(selected), flush=True)
    assert present[required].all()
    return values


def assign(old, choices, deficits, buyers, short, heads, long, scale):
    compare = np.column_stack([old[:, -1], choices.clip(min=0)])
    original = local.TAU * local.measure(buyers, short, compare)
    result = [old]
    for x in heads:
        modified = local.TAU * local.measure(x, long, compare)
        increment = modified - original
        margin = deficits + scale * (increment[:, 1:] - increment[:, :1])
        margin = np.where(choices >= 0, margin, -np.inf)
        out = old.copy()
        selected = margin.argmax(1)
        take = margin[np.arange(len(old)), selected] > 0
        out[take, -1] = choices[np.flatnonzero(take), selected[take]]
        assert (np.diff(np.sort(out, axis=1), axis=1) > 0).all()
        result.append(out)
    return np.stack(result)


def predict(test):
    local.ROOT.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True)
    short = np.load(local.file(2))['v']
    ids, anchor, menus, buyers, heads, items = inputs(test, short)
    with complete.original.FileLock(str(complete.original.ROOTX / 'runner.lock'), timeout=180):
        long = gallery(items)
    scale = float(np.median(np.load(local.PRE)['w']))
    out = np.stack([assign(old, p, s, buyers, short, heads, long, scale)
                    for old, (p, s) in zip(anchor, menus)])
    return ids, out


def local_report(verify):
    path = ROOT / 'validation.npz'
    keys = [local.sha(p) for p in [Path(__file__), CK, local.PRE, local.file(2), release.RELEASE,
             release.V103 / 'swap_predictions.npz', release.V102 / 'held_scores.npz',
             *[local.ROOT / f'{KEY}{mode}.pt' for mode in MODES]]]
    if not path.exists() or verify:
        ids, result = predict(False)
        if path.exists():
            previous = np.load(path)
            assert previous['source'].tolist() == keys
            np.testing.assert_array_equal(previous['ids'], ids)
            np.testing.assert_array_equal(previous['top'], result)
        else:
            assert not verify
            local.save(path, ids=ids, top=result, source=keys, commit=local.commit())
    z = np.load(path)
    assert z['source'].tolist() == keys
    data = np.load(release.L / 'layout.npz')
    np.testing.assert_array_equal(z['ids'], data['qids'][-4000:])
    gold = data['gold'][-4000:]
    report = {}
    entries, errors, expected = [], {}, {}
    for i, view in enumerate(VIEWS):
        top = z['top'][i]
        r = np.stack([release.rank(gold, t) for t in top])
        info = {}
        for j, mode in enumerate(('base', *MODES)):
            result = release.contrast((r[j], top[j]), (r[0], top[0]))
            result.update(r10=float((r[j] <= 10).mean()))
            info[mode] = result
            name = f'leaf103_{mode}'
            row = release.describe(name, r[j], 10, r[0], view, 'verified v103 with 384-token listing delta',
                                   'python leaf384_export.py', 0.)
            row.update(baseline_version='v103_cross_swap', validation_queries=len(gold),
                       git_commit=str(z['commit']))
            entries.append(row)
            errors.setdefault(name, []).append((view, z['ids'], r[0], r[j]))
            expected[name, view] = (r[0] <= 10, r[j] <= 10, z['ids'])
        print(view, [(k, m['hits'], m['new'], m['lost'], m['net']) for k, m in info.items()], flush=True)
        report[view] = info
    receipt = local.F / 'leaf384_v103.json'
    with release.FileLock(str(release.L.parent / 'v405_comparisons/paired.lock')):
        if receipt.exists():
            assert local.read(receipt) == report
        else:
            assert not verify
            release.update_experiments(entries)
            for name, rows in errors.items():
                release.log_errors(name, rows)
            local.record(receipt, report)
    if verify:
        release.ledger(expected, (b'leaf103_',))
    return report


def export(validation):
    passed = [mode for mode in MODES if all(validation[v][mode]['net'] > 0 for v in VIEWS)]
    if not passed:
        print('no v103 E5 variant improved both views', flush=True)
        return
    cfg = release.anchors()
    ids, top = predict(True)
    catalog = np.array([r['item_id'] for r in release.records('catalog.json')])
    from v04_rival_fusion import read_anchors
    np.testing.assert_array_equal(top[0, 0], read_anchors(Path(cfg['submission']), ids, catalog))
    for mode in passed:
        version = f'v103_e5_384_{mode}'
        target = Path('submission') / version / Path(cfg['submission']).name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix('.pending')
        predictions = top[0, MODES.index(mode) + 1]
        release.submit(None, temporary, ids.tolist(), catalog[predictions].tolist())
        release.check(temporary, release.DATA)
        if target.exists():
            assert local.sha(temporary) == local.sha(target)
            temporary.unlink()
        else:
            temporary.rename(target)
        location = Path('releases') / version / 'submission_check.json'
        location.parent.mkdir(parents=True, exist_ok=True)
        note = dict(submission=target.as_posix(), sha256=local.sha(target), rows=len(ids),
                    validation={view:validation[view][mode] for view in VIEWS},
                    base=cfg['version'], uploaded=False, git_commit=local.commit())
        if not location.exists():
            local.record(location, note)
        else:
            assert local.read(location) == note
        print('CSV', target.as_posix(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', action='store_true')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    with local.threadpool_limits(3):
        release.anchors()
        ROOT.mkdir(parents=True, exist_ok=True)
        outcome = local_report(args.verify)
        if args.export:
            export(outcome)

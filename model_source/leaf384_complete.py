"""Complete the preselected second leaf384 block with the frozen model.

The original experiment files and receipts are read-only. Each finished shard
is committed atomically, so a restart can skip all successfully scored items.
"""
from pathlib import Path
import argparse
import time

import numpy as np
import torch
from torch.nn.functional import normalize

import leaf384_score as original

DIRECTORY = original.ROOT / 'leaf384_completion'
BLOCK = DIRECTORY / 'part1.npz'
SHARD_SIZE = 640
BATCH_SIZE = 16


def read_input():
    first, second = original.blocks()
    with np.load(original.cache(0)) as archive:
        np.testing.assert_array_equal(archive['rows'], first[0])
        np.testing.assert_array_equal(archive['ids'], first[1])
        assert archive['source'].tolist() == original.source()
    rows, ids = second
    tokens = np.load(original.TOK)['tokens']
    ordered = ids[np.argsort(np.count_nonzero(tokens[ids], axis=1), kind='stable')]
    signature = [original.sha(Path(__file__)), original.sha(original.cache(0)), *original.source()]
    return rows, ordered, tokens, signature


def replay_group(net, tokens, center, ids):
    values = []
    for start in range(0, len(ids), BATCH_SIZE):
        group = ids[start:start + BATCH_SIZE]
        features = original.embed(net, original.batch(tokens, group), False)
        values.append(normalize(features - center).cpu().numpy())
    return np.concatenate(values)


@torch.inference_mode()
def compute(verify):
    rows, ordered, tokens, signature = read_input()
    if BLOCK.exists():
        with np.load(BLOCK) as result:
            assert result['source'].tolist() == signature
            np.testing.assert_array_equal(result['rows'], rows)
            np.testing.assert_array_equal(result['ids'], np.sort(ordered))
            if not verify:
                print('full second block cached', len(ordered), flush=True)
                return

    DIRECTORY.mkdir(exist_ok=True)
    state = torch.load(original.CK, map_location='cpu', weights_only=True)
    assert state['sig'] == original.key() and state['done'] == 192
    net = original.setup()
    original.load(net, state['state'])
    center = torch.tensor(original.vectors('passage', 50000), device='cuda').mean(0)
    torch.cuda.reset_peak_memory_stats()

    if verify:
        sample = np.arange(len(ordered) - 1, -1, -103)
        ids = ordered[sample]
        original.pause()
        actual = replay_group(net, tokens, center, ids)
        with np.load(BLOCK) as result:
            sealed = result['x'][np.searchsorted(result['ids'], ids)]
        cosine = (actual * sealed).sum(axis=1)
        assert cosine.min() > 0.9999
        print('verified', len(ids), float(cosine.min()), flush=True)
        return

    shards = []
    for start in range(0, len(ordered), SHARD_SIZE):
        ids = ordered[start:start + SHARD_SIZE]
        path = DIRECTORY / f'shard_{start:05}.npz'
        if not path.exists():
            tick = time.perf_counter()
            packs = []
            for subset in np.array_split(ids, 2):
                original.pause()
                packs.append(replay_group(net, tokens, center, subset))
            values = np.concatenate(packs)
            np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1., atol=0.0001)
            original.save(path, ids=ids, x=values, source=signature, seconds=time.perf_counter() - tick,
                          peak=torch.cuda.max_memory_allocated() / 2**20)
        with np.load(path) as result:
            assert result['source'].tolist() == signature
            np.testing.assert_array_equal(result['ids'], ids)
            shards.append((result['x'], float(result['seconds']), float(result['peak'])))
        print('second block', start + len(ids), len(ordered), flush=True)

    ix = np.argsort(ordered)
    original.save(BLOCK, rows=rows, ids=ordered[ix], x=np.vstack([x[0] for x in shards])[ix],
                  source=signature, seconds=sum(x[1] for x in shards), peak=max(x[2] for x in shards),
                  commit=original.commit())
    print('full second block completed', len(ordered), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    settings = parser.parse_args()
    torch.set_num_threads(2)
    with original.threadpool_limits(2), original.FileLock(str(original.ROOTX / 'runner.lock'), timeout=120):
        compute(settings.verify)

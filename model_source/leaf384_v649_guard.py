"""Fixed, CPU-only agreement checks on the exact archived v649 comparison."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import BertConfig, BertModel
from safetensors.torch import load_file

import leaf384_v649 as previous
import leaf384_replicate as internal
from e5_v1_index import verify as model_path

NAMES = ('expanded', 'agreement', 'mean')
OUTPUT = previous.DIR / 'reader_agreement.npz'
REPORT = previous.F / 'leaf384_v649_agreement.json'
COMMAND = 'python leaf384_v649_guard.py'


def consensus(old, reference, contender):
    # Only common entrants and common departures can change membership.
    out = old.copy()
    for i in range(len(old)):
        entrants = contender[i, ~np.isin(contender[i], old[i]) & np.isin(contender[i], reference[i])]
        exits = np.flatnonzero(~np.isin(old[i], contender[i]) & ~np.isin(old[i], reference[i]))
        n = min(len(entrants), len(exits))
        out[i, exits[:n]] = entrants[:n]
    assert (np.diff(np.sort(out, axis=1), axis=1) > 0).all()
    return out


@torch.inference_mode()
def buyers():
    x = previous.vectors('individual', 24000)[4000:]
    tokens, repair = previous.tokens()
    if len(repair):
        directory = model_path()
        cfg = BertConfig.from_json_file(str(directory / 'config.json'))
        cfg._attn_implementation = 'sdpa'
        with torch.device('meta'):
            net = BertModel(cfg)
        weights = load_file(str(directory / 'model.safetensors'), device='cpu')
        positions = weights.pop('embeddings.position_ids')
        net.load_state_dict(weights, strict=True, assign=True)
        net.embeddings.position_ids = positions
        net.embeddings.token_type_ids = torch.zeros_like(positions)
        net.eval()

        def rows(ix):
            batch = torch.as_tensor(tokens[ix], dtype=torch.long)
            valid = batch.ne(0)
            state = net(input_ids=batch, attention_mask=valid.long()).last_hidden_state
            return normalize((state * valid[:, :, None]).sum(1)).numpy()

        probe = np.setdiff1d(np.arange(len(x)),repair)[:8]
        assert np.min(np.sum(x[probe] * rows(probe), axis=1)) > .9999
        x[repair] = rows(repair)
    fit, _ = previous.e5.partition(2)
    x -= previous.individual_training()[0][fit].mean((0, 1))
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1.e-7)
    return x.reshape(4000, 5, 1024), np.unique(repair // 5)


def cached_gallery():
    # Internal and previous v103/v649 encodes already contain every active listing.
    values = np.zeros((50000, 1024),'f')
    seen = np.zeros(50000, bool)
    e5 = previous.e5
    paths = [e5.batch_file(0), e5.complete.BLOCK, *sorted((e5.ROOT / 'listings').glob('*.npz'))]
    src = [previous.c150.sha(Path('leaf384_export.py')), *e5.key(), previous.c150.sha(previous.CK)]
    _, _, _, seal = e5.complete.read_input()
    for j,path in enumerate(paths):
        with np.load(path) as z:
            expected = e5.complete.original.source() if j == 0 else seal if j == 1 else src
            assert z['source'].tolist() == expected
            ids = z['ids']
            assert not seen[ids].any()
            values[ids] = z['x']
            seen[ids] = True
    return values, seen


def audit_internal():
    q, variants, baseline, _, _, _, _, _ = internal.freeze()
    catalog = previous.c150.design()[0]
    g = catalog[q]
    z = np.load(previous.c150.P)
    static = np.load(previous.c150.PRE)
    gallery, present = cached_gallery()
    fit, _ = previous.e5.partition(2)
    real, expanded = previous.e5.load_heads(previous.c150.data(fit)[q])
    results = []
    for k in range(2):
        old, gold_reader, learned = (variants[k,i] for i in [0, 2, 4])
        p = z['p'][k]
        use = z['alive'][k]
        assert present[p[use]].all()
        fixed = np.where(use, static['base'][k], -np.inf)
        evidence = static['evidence'][k]
        weight = static['w'][k,:,None]
        combined = (previous.c150.measure(real, gallery, p) + previous.c150.measure(expanded, gallery, p)) * .5
        delta = weight * (previous.c150.TAU * combined - evidence)
        mean = previous.c150.choose(old, p, z['cap'][k], np.stack([fixed, fixed+delta]))[-1]
        guard = consensus(old, gold_reader, learned)
        values = [int((g[:,None]==r).any(1).sum()) for r in (old, learned, guard, mean)]
        results.append(values)
    print('1920 internal baseline/expanded/agreement/mean', results, flush=True)
    return results


def freeze(verify):
    start = time.perf_counter()
    previous.e5.release.anchors()
    groups, paths = previous.archive()
    original_expanded = np.load(previous.RESULT)
    prior_coef = float(original_expanded['coefficient'])
    x, repaired = buyers()
    real, pseudo = previous.e5.load_heads(x)
    parent = x.mean(1)
    short = np.load(previous.c150.file(2))['v']
    long, present = cached_gallery()
    all_lists = []
    for k,(old,p,base,live,seats,references) in enumerate(groups):
        exact = original_expanded['top'][k]
        assert present[p[live]].all()
        root = previous.c150.measure(parent,short,p)
        official = previous.c150.TAU * prior_coef
        delta_real = official * (previous.c150.measure(real,long,p) - root)
        delta_pseudo = official * (previous.c150.measure(pseudo,long,p) - root)
        predicted = previous.decide(old,p,base,live,seats,delta_pseudo)
        mismatch = (exact != predicted).any(1)
        assert (np.flatnonzero(mismatch).size <= len(repaired)
                and np.isin(np.flatnonzero(mismatch),repaired).all())
        real_top = previous.decide(old,p,base,live,seats,delta_real)
        agree = consensus(old,real_top,exact)
        blended = previous.decide(old,p,base,live,seats,(delta_real+delta_pseudo)*.5)
        agree[mismatch] = exact[mismatch]
        blended[mismatch] = exact[mismatch]
        for changed in (agree,blended):
            assert np.array_equal(changed[references[old]], old[references[old]])
        all_lists.append([exact,agree,blended])
    keys = [previous.c150.sha(p) for p in (Path(__file__), previous.RESULT, previous.CK,
                previous.c150.PRE, previous.c150.file(2), *paths,
                *[previous.c150.ROOT / f'{previous.e5.KEY}{n}.pt' for n in ('real','expanded')])]
    z = dict(top=np.stack(all_lists), proof=keys, check_repaired=repaired)
    if OUTPUT.exists():
        old = np.load(OUTPUT)
        for name,value in z.items():
            np.testing.assert_array_equal(old[name], value)
    else:
        assert not verify
        previous.c150.save(OUTPUT, **z, seconds=time.perf_counter()-start, commit=previous.c150.commit())
    print('sealed historical predictions', len(all_lists), flush=True)


def evaluate(verify, development):
    layout = np.load(previous.R/'v257_local_index/layout.npz')
    q, gold = (layout[key][-4000:] for key in ('qids','gold'))
    old = np.load(previous.B)
    archive = np.load(OUTPUT)
    notes = dict(seal=previous.c150.sha(OUTPUT), development=development)
    rows, expected = [], {}
    errors = {name:[] for name in NAMES}
    paired = []
    for i,view in enumerate(previous.V):
        b = previous.rank(gold,old[view])
        top = archive['top'][i]
        r = [previous.rank(gold,t) for t in top]
        d = np.array([x <= 10 for x in r]).astype(int) - (b <= 10)
        info = {}
        for k,n in enumerate(NAMES):
            item = previous.c150.contrast((r[k],top[k]),(b,old[view]))
            item.update(vs_expanded=int((d[k]-d[0]).sum()), interval=previous.ci(d[k]),
                        paired_vs_expanded=previous.ci(d[k]-d[0]))
            info[n] = item
            label = 'leaf384_agreement_' + n
            row = previous.describe(label,r[k],10,b,view,'frozen two-reader comparison',COMMAND,float(archive['seconds']))
            row.update(baseline_version='v649_protected_origin',validation_queries=4000,git_commit=str(archive['commit']))
            rows.append(row)
            errors[n].append((view,q,b,r[k]))
            expected[label,view] = (b<=10,r[k]<=10,q)
        notes[view] = info
        paired.append(d)
        print(view,[(name,m['hits'],m['new'],m['lost'],m['net'],m['vs_expanded'])
                    for name,m in info.items()],flush=True)
    net = np.mean(paired,axis=0)
    notes['paired_vs_expanded'] = {name:previous.ci(net[i]-net[0]) for i,name in enumerate(NAMES[1:],1)}
    print('paired net vs earlier expanded',notes['paired_vs_expanded'],flush=True)
    with previous.e5.complete.original.FileLock(str(previous.R/'v405_comparisons/paired.lock')):
        if REPORT.exists():
            assert previous.read(REPORT)==notes
        else:
            assert not verify
            previous.update_experiments(rows)
            for name,changes in errors.items():
                previous.log_errors('leaf384_agreement_'+name,changes)
            previous.record(REPORT,notes)
    if verify:
        previous.ledger(expected,(b'leaf384_agreement_',))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(3)
    with previous.c150.threadpool_limits(3):
        development=audit_internal()
        freeze(args.verify)
        evaluate(args.verify,development)

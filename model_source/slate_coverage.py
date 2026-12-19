"""Audit v197 losses and sequential filters on the v191 neural correction path."""

import json
from pathlib import Path

import numpy as np


OUT = Path("outputs/v199_slate_coverage")
SOURCE = Path("outputs/v191_cold_text_slate")
HEADS = ("v119_cross_evidence", "v121_full_cross_evidence")


def ranks(pool, score, gold):
    order = np.argsort(-np.where(pool >= 0, score, -np.inf), axis=1, kind="stable")
    sorted_pool = np.take_along_axis(pool, order, 1)
    match = sorted_pool == gold[:, None]
    return np.where(match.any(1), match.argmax(1) + 1, 50001)


def audit():
    OUT.mkdir(exist_ok=True)
    result = {}
    with (np.load(SOURCE / "plan.npz") as plan,
          np.load("outputs/v38_lexical_translation/benchmark.npz") as truth,
          np.load("outputs/v197_dual_slate_guard/predictions.npz") as final,
          np.load(SOURCE / "result.npz") as model,
          np.load("outputs/v193_joint_titles/result.npz") as title):
        qids, gold = plan["qids"], plan["gold"]
        assert np.array_equal(qids, truth["qids"]) and np.array_equal(qids, final["qids"])
        assert np.array_equal(gold, truth["gold"])
        for i, view in enumerate(("main", "alternate")):
            old, new = plan["anchor"][i], final[view + "_v197_title_veto"]
            known = truth[view + "_known"].astype(bool)
            depth = []
            for folder in HEADS:
                with np.load(Path("outputs") / folder / "predictions.npz") as z:
                    assert np.array_equal(qids, z["qids"])
                    depth.append(ranks(z[view + "_pool"], z[view + "_probability"], gold))
            best = np.minimum(*depth)
            miss = ~(new == gold[:, None]).any(1)
            lost = miss & (old == gold[:, None]).any(1)
            items, slots, prior = (plan[k][i] for k in ("items", "slots", "prior"))
            restore = plan["restore"][i]
            match = (items == gold[:, None]) & (slots < 0)
            valid = (prior > 0).all(2) & (items >= 0)
            logp = np.log(prior.clip(1e-12))
            ratio = logp[:, :, None] - logp[:, None, :]
            allowed = (valid & match)[:, :, None] & (valid & (slots >= 0))[:, None, :]
            allowed &= ratio.min(-1) > np.log(.8)
            neural = np.log(model["held_joint"][restore, :-1].clip(1e-12))
            other = title["held"][restore, :-1]
            nominated = np.zeros_like(miss)
            for signal in (neural, other):
                diff = signal[:, :, None] - signal[:, None, :]
                nominated |= (allowed & (diff > 0) & (ratio.mean(-1) + .5 * diff > np.log(2))).any((1, 2))
            # These buckets partition all v197 misses, including hits evicted by the corrections.
            stages = [("lost_v170", lost), ("outside_pool", best > 50000),
                      ("below_50", best > 50), ("indexed_in_50", known[gold]),
                      ("not_in_slate", ~match.any(1)), ("prior_blocked", ~allowed.any((1, 2))),
                      ("text_margin", ~nominated), ("final_choice", miss)]
            remaining = miss.copy()
            counts = {}
            for key, mask in stages:
                counts[key] = int((remaining & mask).sum())
                remaining &= ~mask
            assert sum(counts.values()) == miss.sum()
            result[view] = dict(misses=int(miss.sum()), indexed_misses=int((miss & known[gold]).sum()),
                                unindexed_misses=int((miss & ~known[gold]).sum()), stages=counts,
                                oracle={k: float((best <= k).mean()) for k in (50, 100, 200, 300)},
                                additional_at_depth={k: int((miss & (best <= k)).sum()) for k in (50, 100, 200, 300)})
            print(view, result[view])
    (OUT / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    audit()

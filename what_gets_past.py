"""A check is meant to stop a false claim before it is reported. Which checks do?

A claim here is "this person's signal predicts these outcomes", made when the usual test (random
folds, better than shuffled outcomes, p < 0.05) says yes. If the signal and the outcomes come from two
different people, the claim is false for sure. A check runs the same analysis on data where the right
answer is known to be no. If it says yes there too, the claim is withdrawn.

  shuffled   the known no is the same signal with every column shuffled on its own, the check proposed
             for data-analysis agents by Rewolinski et al. (2026, "Sanity Checks for Agentic Data Science")
  stranger   the known no is one more stranger's signal, left in its own order

Rules, fixed on 24 Dec 2026 before the first run:
  1. Sessions, matching, folds, ridge regression and the 5% level are those of stress.py.
  2. Main result: the share of false claims that pass each check. With several strangers, one yes is
     enough to withdraw the claim. The share is averaged over every possible draw of strangers.
  3. Also reported: the share of claims from people's own signals that pass. A check that finds the
     analysis broken withdraws those too, which is why it is a check and not the fix (own_vs_stranger.py).
  4. Prediction: shuffling lets through about 95% of the false claims everywhere, because the usual test is
     built to say no to shuffled data 95% of the time. One stranger stops at least twice as many as
     shuffling in every setting, and most where the usual test is worst.

    python what_gets_past.py drivers data      # or: drivers confirm, wristband ridge, mouse ridge
"""
import csv
import sys
from math import comb
from pathlib import Path

import numpy as np

from own_vs_stranger import people, r2, wrong_driver

HERE = Path(__file__).resolve().parent
DRAWS, STRANGERS = 200, (1, 3, 5)


def yes(model, Z, v, seed):
    """The usual test."""
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(v)), wrong_driver.FOLDS)
    R = r2(model, Z, np.column_stack([v] + [rng.permutation(v) for _ in range(DRAWS)]), folds)
    return bool((1 + (R[1:] >= R[0]).sum()) / (1 + DRAWS) < 0.05)


def passes(others, k):
    """Chance that k strangers drawn from these all say no."""
    m, no = len(others), len(others) - sum(others)
    return comb(no, k) / comb(m, k)


def main(kind, which):
    D, model, least = people(kind, which)
    names, rows = list(D), []
    for q, b in enumerate(names):
        for k, a in enumerate(names):
            own = a == b
            if not own and D[a][0] == D[b][0]:
                continue
            i, j = (np.arange(len(D[b][1])),) * 2 if own else wrong_driver.match(D[a][1], D[b][1])
            if len(i) < least:
                continue
            Z = D[a][2][i]
            mixed = np.random.default_rng([k, q, 1]).permuted(Z, axis=0)
            for g, (target, y) in enumerate(D[b][3].items()):
                rows.append({"a": a, "b": b, "target": target, "own": own, "claim": yes(model, Z, y[j], [k, q, g]),
                             "on_shuffled": yes(model, mixed, y[j], [k, q, g, 1])})
    out = HERE / "results" / f"checks_{kind}_{which}"
    with open(f"{out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    L = [f"[{kind} {which}]"]
    for target in dict.fromkeys(r["target"] for r in rows):
        T = [r for r in rows if r["target"] == target]
        far = [r for r in T if not r["own"]]
        L.append(f"  {target:13s} false claims: {sum(r['claim'] for r in far)} of {len(far)} impossible pairs ({100 * np.mean([r['claim'] for r in far]):.0f}%), "
                 f"yes to shuffled data {100 * np.mean([r['on_shuffled'] for r in far]):.0f}%")
        for what, own in (("false claims", False), ("own-signal claims", True)):
            claims = [r for r in T if r["own"] == own and r["claim"]]
            S = {k: [] for k in STRANGERS}
            for r in claims:
                others = [s["claim"] for s in far if s["b"] == r["b"] and D[s["a"]][0] != D[r["a"]][0]]
                for k in STRANGERS:
                    if len(others) >= max(STRANGERS):
                        S[k].append(passes(others, k))
            L.append(f"    {what:18s} that pass: shuffled {100 * np.mean([not r['on_shuffled'] for r in claims]):3.0f}%   " +
                     "   ".join(f"{k} stranger{'s' * (k > 1)} {100 * np.mean(S[k]):3.0f}%" for k in STRANGERS) + f"   (of {len(claims)})")
    Path(f"{out}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])

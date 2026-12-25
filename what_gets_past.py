"""A check is meant to stop a false claim before it is reported. Which checks do?

A claim here is "this person's signal predicts these outcomes", made when the usual test (random
folds, better than shuffled outcomes, p < 0.05) says yes. If the signal and the outcomes come from two
different people, the claim is false for sure. A check runs the same analysis on data where the right
answer is known to be no. If it says yes there too, the claim is withdrawn.

  shuffled   the known no is the same signal with every column shuffled on its own, the check proposed
             for data-analysis agents by Rewolinski et al. (2026, "Sanity Checks for Agentic Data Science")
  stranger   the known no is one more stranger's signal, left in its own order
  shifted    the known no is the same signal rolled in time by at least 10% of the session, the usual
             way to keep a signal's drift when there is no second person
  audit      not a known no, but a second look: the model is fitted on half of the rows, and its predictions are
             tested once on the other half, against 200 permutations of the outcomes (Spearman, p < 0.05). The claim
             stands if the audit says yes as well. This is what the audit for scientific agents by Liu et al. (2026,
             "Controlling False Discoveries via Auditing Scientific Agents") does when rows count as independent. For
             claims about time their audit permutes whole panels, which is a swap of strangers, and it needs 25 of
             them. So this shows what happens without that step. It is not a test of their full method

Rules, fixed on 24 Dec 2026 before the first run:
  1. Sessions, matching, folds, ridge regression and the 5% level are those of stress.py.
  2. Main result: the share of false claims that pass each check. With several strangers, one yes is
     enough to withdraw the claim. The share is averaged over every possible draw of strangers.
  3. Also reported: the share of claims from people's own signals that pass. A check that finds the
     analysis broken withdraws those too, which is why it is a check and not the fix (own_vs_stranger.py).
  4. Prediction: shuffling lets through about 95% of the false claims everywhere, because the usual test is
     built to say no to shuffled data 95% of the time. One stranger stops at least twice as many as
     shuffling in every setting, and most where the usual test is worst.
  5. Added later that day, after rules 1 to 4 had been run and before the first run of this one: shifted.
     Every claim is checked with five random shifts, and the share that pass is averaged over every choice
     of 1, 3 or 5 of them. Prediction: a shift keeps most of the drift, so it stops at least twice as many
     false claims as shuffling in every setting. It breaks the drift where the end meets the beginning, so it
     stops fewer than the same number of strangers in at least five of the seven settings.
  6. Added at 21:27 that day, before the first run of this one: audit, on all twelve settings (the seven and the five
     everyday tables). Rows are withheld in two ways: a random half, or the later half of the recording. Prediction:
     permuting rows makes the same mistake on withheld rows as on the others. So a random half lets through at least
     90% of the false claims in every setting. The later half lets through less, but at least 25% in at least
     eight of the twelve.
     Result: both numbers were too high. A random half lets through 54 to 100%, 90% or more in seven settings, and the
     later half 15 to 94%, over 25% in six. A sound audit at this level lets through 5%.

    python what_gets_past.py drivers data      # or: drivers confirm, wristband ridge, mouse ridge, weeks bikes
"""
import csv
import sys
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from own_vs_stranger import people, r2, wrong_driver

HERE = Path(__file__).resolve().parent
DRAWS, STRANGERS, SHIFTS = 200, (1, 3, 5), 5


def yes(model, Z, v, seed):
    """The usual test."""
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(v)), wrong_driver.FOLDS)
    R = r2(model, Z, np.column_stack([v] + [rng.permutation(v) for _ in range(DRAWS)]), folds)
    return bool((1 + (R[1:] >= R[0]).sum()) / (1 + DRAWS) < 0.05)


def shifts(model, Z, v, seed):
    """How many of five shifted copies of the signal get a yes."""
    n, rng = len(v), np.random.default_rng(seed)
    return sum(yes(model, np.roll(Z, by, axis=0), v, [*seed, s]) for s, by in enumerate(rng.integers(n // 10, n - n // 10, SHIFTS)))


def audit(Z, v, seed, later):
    """Ridge fitted on one half of the rows. Do its predictions rank the outcomes of the withheld half?"""
    n, rng = len(v), np.random.default_rng(seed)
    order = np.arange(n) if later else rng.permutation(n)
    a, b = order[:n // 2], order[n // 2:]
    m, s = Z[a].mean(0), Z[a].std(0) + 1e-9
    A = (Z[a] - m) / s
    w = np.linalg.solve(A.T @ A + wrong_driver.LAM * np.eye(A.shape[1]), A.T @ (v[a] - v[a].mean()))
    x, y = rankdata((Z[b] - m) / s @ w), rankdata(v[b])
    r = (x - x.mean()) @ np.column_stack([y] + [rng.permutation(y) for _ in range(DRAWS)])
    return bool((1 + (r[1:] >= r[0]).sum()) / (1 + DRAWS) < 0.05)


def passes(others, k):
    """Chance that k controls drawn from these all say no."""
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
                claim = yes(model, Z, y[j], [k, q, g])
                rows.append({"a": a, "b": b, "target": target, "own": own, "claim": claim, "on_shuffled": yes(model, mixed, y[j], [k, q, g, 1]),
                             "yes_to_shifts": shifts(model, Z, y[j], [k, q, g, 2]) if claim else "",
                             "audit_random_half": audit(Z, y[j], [k, q, g, 3], False) if claim else "",
                             "audit_later_half": audit(Z, y[j], [k, q, g, 4], True) if claim else ""})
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
                    if len(others) >= k:
                        S[k].append(passes(others, k))
            L.append(f"    {what:18s} that pass: shuffled {100 * np.mean([not r['on_shuffled'] for r in claims]):3.0f}%   " +
                     "   ".join(f"{k} stranger{'s' * (k > 1)} {100 * np.mean(S[k] or [np.nan]):3.0f}%" for k in STRANGERS) + f"   (of {len(claims)})")
            P = {k: 100 * np.mean([passes([1] * r["yes_to_shifts"] + [0] * (SHIFTS - r["yes_to_shifts"]), k) for r in claims]) for k in STRANGERS}
            L.append(f"    {'':18s}            audit on withheld rows: " + "   ".join(
                f"{name} half {100 * np.mean([r[f'audit_{name}_half'] for r in claims]):3.0f}%" for name in ("random", "later")))
            L.append(f"    {'':18s}                          " + "   ".join(f"{k} shift{'s' * (k > 1)}    {P[k]:3.0f}%" for k in STRANGERS))
    Path(f"{out}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])

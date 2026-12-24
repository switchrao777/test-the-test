"""Leave-one-driver-out: is "alert or drowsy" read from the brain, or from the clock?

Most papers on this data train on other drivers and test on a new one. Labels follow Cui et al.
2022 (arXiv 2107.09507): alert if this reaction and the mean of the 90 s before it are both under
1.5 times the driver's fast reactions (5th percentile), drowsy if both are over 2.5 times.

Rules, fixed on 24 Dec 2026 before the first run:
  1. Sessions with at least 20 alert and 20 drowsy drifts. Features: the 20 band powers,
     standardised within each session without using labels.
  2. Class-balanced ridge classifier trained on every other driver.
  3. right brain   driver B's brain, driver B's labels
     wrong brain   driver A's brain at the same time into the drive, driver B's labels, with both
                   drivers left out of training (averaged over all A)
     clock         no brain: a model of time since the start (t and t squared)
  4. Score: balanced accuracy, chance 50%. Ranges are 95% intervals from resampling drivers.
     The brain-specific part is right brain minus wrong brain.

    python new_driver.py            # first sessions
    python new_driver.py confirm    # sessions not used by wrong_driver.py
"""
import sys

import numpy as np

from stress import load
from wrong_driver import HERE, match


def labels(d):
    t, rt = d["t"], d["rt"]
    fast = np.percentile(rt, 5)
    before = [rt[(t >= s - 90) & (t < s)] for s in t]
    g = np.array([w.mean() if len(w) else np.nan for w in before])
    return np.where((rt < 1.5 * fast) & (g < 1.5 * fast), -1, np.where((rt > 2.5 * fast) & (g > 2.5 * fast), 1, 0))


def z(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-9)


def train(Z, y):
    w = np.where(y > 0, 0.5 / (y > 0).sum(), 0.5 / (y < 0).sum()) * len(y)
    A = np.column_stack([np.ones(len(Z)), Z])
    return np.linalg.solve(A.T @ (A * w[:, None]) + np.diag([0] + [10.0] * Z.shape[1]), A.T @ (w * y))


def score(b, Z, y):
    s = np.sign(b[0] + Z @ b[1:])
    return np.mean([np.mean(s[y == c] == c) for c in (-1, 1)])


def main(folder="data"):
    D = {}
    for k, d in load(folder).items():
        y = labels(d)
        if min((y < 0).sum(), (y > 0).sum()) >= 20:
            D[k] = {"who": d["driver"], "t": d["t"], "y": y, "Z": z(d["regions"]),
                    "c": np.column_stack([d["t"], d["t"] ** 2]) / [3600, 3600 ** 2]}
    def fit(out, key):
        use = [d for d in D.values() if d["who"] not in out]
        y = np.concatenate([d["y"] for d in use])
        return train(np.concatenate([d[key] for d in use])[y != 0], y[y != 0])
    rows, memo = [], {}
    for kb, B in D.items():
        on = B["y"] != 0
        right = score(fit((B["who"],), "Z"), B["Z"][on], B["y"][on])
        clock = score(fit((B["who"],), "c"), B["c"][on], B["y"][on])
        wrong = []
        for ka, A in D.items():
            if A["who"] == B["who"]:
                continue
            i, j = match(A["t"], B["t"])
            keep = B["y"][j] != 0
            yy = B["y"][j][keep]
            if min((yy < 0).sum(), (yy > 0).sum()) < 10:
                continue
            pair = tuple(sorted((A["who"], B["who"])))
            if pair not in memo:
                memo[pair] = fit(pair, "Z")
            wrong.append(score(memo[pair], A["Z"][i][keep], yy))
        rows.append((B["who"], right, np.mean(wrong), clock))
    who, v = np.array([r[0] for r in rows]), np.array([r[1:] for r in rows])
    names, rng, boot = np.unique(who), np.random.default_rng(0), []
    v = np.column_stack([v, v[:, 0] - v[:, 1], v[:, 0] - v[:, 2]])
    for _ in range(5000):
        boot.append(np.concatenate([v[who == n] for n in rng.choice(names, len(names))]).mean(0))
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    L = [f"[{folder}] {len(rows)} sessions from {len(names)} drivers have enough alert and drowsy drifts",
         "balanced accuracy on a driver the model never saw (chance 50%)"]
    for k, n in enumerate(("right brain", "wrong brain", "clock, no brain", "right minus wrong", "right minus clock")):
        L.append(f"  {n:18s}{100 * v[:, k].mean():5.1f}%  ({100 * lo[k]:.1f} to {100 * hi[k]:.1f})")
    L.append(f"  right brain beats wrong brain in {(v[:, 3] > 0).sum()} of {len(v)} sessions, and the clock in {(v[:, 4] > 0).sum()}")
    (HERE.parent / "results" / f"new_driver_{folder}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:2])

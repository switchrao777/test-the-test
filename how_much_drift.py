"""How wrong will the usual test be? A prediction from the drift alone, with nothing to tune.

If a signal X says nothing about an outcome y, a regression on p features still explains some of y. When the
values of y are independent, that share is about p / n, and shuffling y measures it. When y drifts, its
correlation over time is a matrix C, and the explained part is a weighted sum of p chi-square variables, with the
eigenvalues of Q'CQ as weights (Q: an orthonormal basis of X). Without drift every weight is 1. So:

  drift number      the mean weight. 1 means shuffling is fair, 2 means twice as much is explained by chance
  predicted rate    the chance that the weighted sum passes the 5% limit that is right for weights of 1

Nothing here uses the relation between X and y, and nothing is fitted to the false alarm rates.

Rules, fixed on 24 Dec 2026 before the first run:
  1. The same impossible pairs as what_gets_past.py, and its measured yes or no for each.
  2. C comes from the autocorrelation of the paired outcomes, in the order they were recorded, up to the first
     lag where it is zero or less, and zero after that.
  3. Main result: predicted against measured false alarm rate in the seven settings.
  4. Prediction: within 15 percentage points in at least five of the seven. The formula ignores ridge
     shrinkage, the folds and heavy tails, so it can be off. It is reported either way.
Result: within 15 points in four of the seven, so prediction 4 failed. The order of the settings is nearly
right, but every rate is too low (by 4 to 21 points). One likely reason is that the autocorrelation of a
finished recording understates its slowest changes. An improved formula would need new data to test it on.

    python how_much_drift.py drivers data      # or: drivers confirm, wristband ridge, mouse ridge
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import toeplitz
from scipy.stats import chi2

from own_vs_stranger import people, wrong_driver

HERE = Path(__file__).resolve().parent


def memory(y):
    """Autocorrelation, cut at the first lag where it is not positive."""
    y = y - y.mean()
    n = len(y)
    f = np.fft.rfft(y, 2 * n)
    c = np.fft.irfft(f * np.conj(f))[:n]
    c /= c[0]
    stop = np.argmax(c <= 0) if (c <= 0).any() else n
    c[stop:] = 0
    return c


def weights(X, y):
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    Q = U[:, s > 1e-6 * s[0]]
    return np.clip(np.linalg.eigvalsh(Q.T @ toeplitz(memory(y)) @ Q), 0, None)


def predicted(w, rng, draws=4000):
    return float(np.mean(rng.chisquare(1, (draws, len(w))) @ w > chi2.ppf(0.95, len(w))))


def main(kind, which):
    D, _, _ = people(kind, which)
    rows, rng = [], np.random.default_rng(0)
    for r in csv.DictReader(open(HERE / "results" / f"checks_{kind}_{which}.csv")):
        if r["own"] == "True":
            continue
        A, B = D[r["a"]], D[r["b"]]
        i, j = wrong_driver.match(A[1], B[1])
        w = weights(A[2][i], B[3][r["target"]][j])
        rows.append({"a": r["a"], "b": r["b"], "target": r["target"], "measured": int(r["claim"] == "True"), "drift_number": round(w.mean(), 3),
                     "predicted": round(predicted(w, rng), 3)})
    with open(HERE / "results" / f"drift_number_{kind}_{which}.csv", "w", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)
    for target in dict.fromkeys(r["target"] for r in rows):
        q = [r for r in rows if r["target"] == target]
        m, p = (np.array([r[k] for r in q], float) for k in ("measured", "predicted"))
        rank = np.argsort(np.argsort(p)) + 1
        pos = m.sum()
        auc = (rank[m == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(m) - pos)) if 0 < pos < len(m) else np.nan
        print(f"{kind} {which:8s} {target:13s} drift number {np.median([r['drift_number'] for r in q]):5.2f}   predicted {100 * p.mean():3.0f}%   "
              f"measured {100 * m.mean():3.0f}%   tells fooled pairs from others: AUC {auc:.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])

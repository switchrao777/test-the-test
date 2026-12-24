"""Can one driver's brain "predict" another driver's reaction times?

It cannot, so every test that says yes is a false alarm.

Data: Cao et al. 2019, Scientific Data 6:19 (public, 27 drivers, about an hour each). The car
drifts at random moments and the driver steers back. The question papers ask is whether brain
rhythms just before a drift predict the reaction time.

Rules, fixed on 24 Dec 2026 before the first run:
  1. The first session of each driver, by file name. Every drift followed by a steering response.
  2. Features: log power in 4 bands and 5 scalp regions (20 numbers) in the 3 s before the drift.
  3. Target: log reaction time. Second target: reaction time averaged over the last 90 s, which
     drowsiness papers often use as the label.
  4. Driver A's brain is paired with driver B's reactions by time since the first drift, one to
     one, at most 30 s apart. Pairs with fewer than 100 matched drifts are dropped.
  5. Ridge regression, 5 folds. Each test compares the real R2 with 200 null draws, p < 0.05.
     A sound test says yes to about 5% of wrong pairs, or fewer.
  6. Main result: the share of wrong pairs the standard test calls significant, first target.

Tests (folds, null):
  standard   random folds, reactions shuffled
  blocked    folds are blocks of time, reactions shuffled
  circular   random folds, reactions rolled in time by at least 10% of the session

    python wrong_driver.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DRAWS, FOLDS, LAM, GAP, MIN = 200, 5, 1.0, 30.0, 100
TESTS = ("standard", "blocked", "circular")


def match(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= GAP:
            out.append((i, j))
            i, j = i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return np.array(out, int).reshape(-1, 2).T


def r2(Z, Y, folds):
    """Cross-validated R2 of ridge regression for every column of Y, on the same folds."""
    err = np.zeros(Y.shape[1])
    for te in folds:
        tr = np.setdiff1d(np.arange(len(Y)), te)
        m, s, c = Z[tr].mean(0), Z[tr].std(0) + 1e-9, Y[tr].mean(0)
        A = (Z[tr] - m) / s
        B = np.linalg.solve(A.T @ A + LAM * np.eye(A.shape[1]), A.T @ (Y[tr] - c))
        err += ((Y[te] - c - (Z[te] - m) / s @ B) ** 2).sum(0)
    return 1 - err / ((Y - Y.mean(0)) ** 2).sum(0)


def tests(Z, y, rng):
    n = len(y)
    mixed, blocks = np.array_split(rng.permutation(n), FOLDS), np.array_split(np.arange(n), FOLDS)
    shuffled = np.stack([rng.permutation(y) for _ in range(DRAWS)], 1)
    rolled = np.stack([np.roll(y, k) for k in rng.integers(n // 10, n - n // 10, DRAWS)], 1)
    out = {}
    for name, folds, null in (("standard", mixed, shuffled), ("blocked", blocks, shuffled), ("circular", mixed, rolled)):
        r = r2(Z, np.column_stack([y, null]), folds)
        out[name], out[name + "_r2"] = (1 + (r[1:] >= r[0]).sum()) / (1 + DRAWS), r[0]
    return out


def main():
    D = {}
    for f in sorted((HERE / "data").glob("*.npz")):
        d = dict(np.load(f))
        d["t"] = d["t"] - d["t"][0]
        smooth = [d["rt"][(d["t"] > s - 90) & (d["t"] <= s)].mean() for s in d["t"]]
        d["log reaction"], d["90 s average"] = np.log(d["rt"]), np.log(smooth)
        D[f.stem[:3]] = d
    rows = []
    for a, A in D.items():
        for b, B in D.items():
            i, j = match(A["t"], B["t"]) if a != b else (np.arange(len(A["t"])),) * 2
            if len(i) < MIN:
                continue
            for target in ("log reaction", "90 s average"):
                rng = np.random.default_rng([int(a[1:]), int(b[1:])])
                rows.append({"brain": a, "reactions": b, "target": target, "drifts": len(i)}
                            | tests(A["regions"][i], B[target][j], rng))
    out = HERE.parent / "results"
    out.mkdir(exist_ok=True)
    with open(out / "wrong_driver.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    L = [f"{len(D)} drivers. Share of pairs each test calls significant (p < 0.05).", "",
         f"{'':34s}{'pairs':>6s}" + "".join(f"{t:>12s}" for t in TESTS) + f"{'median R2':>12s}"]
    for target in ("log reaction", "90 s average"):
        for wrong in (True, False):
            q = [r for r in rows if r["target"] == target and (r["brain"] != r["reactions"]) == wrong]
            L.append(f"{target + (', WRONG driver' if wrong else ', right driver'):34s}{len(q):6d}" + "".join(
                f"{100 * np.mean([r[t] < 0.05 for r in q]):11.0f}%" for t in TESTS)
                + f"{np.median([r['standard_r2'] for r in q]):12.3f}")
    (out / "wrong_driver.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())

"""Tries to break the wrong-driver result. Rules fixed on 24 Dec 2026, after wrong_driver.py ran
once on the first sessions and before anything here was run.

  models     the same test with ridge, nearest neighbours and a kernel model
  noise      driver A's brain replaced by random numbers: must give about 5%, or the code is wrong
  clock      driver A's brain replaced by time since the start (t and t squared): how far a model
             gets with no brain at all
  confirm    --data confirm: only sessions wrong_driver.py never used, different drivers only.
             Prediction: the standard test is again well above 5% on both targets
  own brain  the fix being tested: a driver's own brain must beat the wrong drivers' brains on the
             same reactions and the same folds. Reported for right drivers (power), and with a
             wrong driver put in the right driver's place (false alarms)

Ranges are 95% intervals from resampling drivers, because pairs that share a driver are not
independent.

    python stress.py --data data --model ridge
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from wrong_driver import DRAWS, FOLDS, HERE, LAM, MIN, TESTS, match

TARGETS = ("log reaction", "90 s average")


def fit(model, X, Y, Q):
    if model == "ridge":
        return Q @ np.linalg.solve(X.T @ X + LAM * np.eye(X.shape[1]), X.T @ Y)
    d = (Q ** 2).sum(1)[:, None] + (X ** 2).sum(1) - 2 * Q @ X.T
    if model == "neighbours":
        return Y[np.argpartition(d, 15, 1)[:, :15]].mean(1)
    k = lambda e: np.exp(-e / (2 * X.shape[1]))
    dx = (X ** 2).sum(1)[:, None] + (X ** 2).sum(1) - 2 * X @ X.T
    return k(d) @ np.linalg.solve(k(dx) + LAM * np.eye(len(X)), Y)


def r2(model, Z, Y, folds):
    err = np.zeros(Y.shape[1])
    for te in folds:
        tr = np.setdiff1d(np.arange(len(Y)), te)
        m, s, c = Z[tr].mean(0), Z[tr].std(0) + 1e-9, Y[tr].mean(0)
        err += ((Y[te] - c - fit(model, (Z[tr] - m) / s, Y[tr] - c, (Z[te] - m) / s)) ** 2).sum(0)
    return 1 - err / ((Y - Y.mean(0)) ** 2).sum(0)


def load(folder):
    D = {}
    for f in sorted((HERE / folder).glob("*.npz")):
        d = dict(np.load(f))
        d["t"] = d["t"] - d["t"][0]
        d["log reaction"] = np.log(d["rt"])
        d["90 s average"] = np.log([d["rt"][(d["t"] > s - 90) & (d["t"] <= s)].mean() for s in d["t"]])
        before = [d["rt"][(d["t"] >= s - 90) & (d["t"] < s)] for s in d["t"]]     # added later: the
        d["90 s before"] = np.log([w.mean() if len(w) else r for w, r in zip(before, d["rt"])])  # exact
        d["driver"] = f.stem[:3]                                  # "global RT" of Cui et al. 2022
        D[f.stem] = d
    return D


def share(rows, key, seed=0):
    """Percent of pairs that are positive, with a driver-resampled 95% interval."""
    names = sorted({r["a"] for r in rows} | {r["b"] for r in rows})
    H = np.full((len(names),) * 2, np.nan)
    ix = {n: i for i, n in enumerate(names)}
    for r in rows:
        H[ix[r["a"]], ix[r["b"]]] = r[key]
    who = np.array([n[:3] for n in names])       # a driver's sessions are drawn together
    drivers = [np.where(who == d)[0] for d in np.unique(who)]
    rng, boot = np.random.default_rng(seed), []
    for _ in range(1000):
        s = np.concatenate([drivers[k] for k in rng.integers(len(drivers), size=len(drivers))])
        boot.append(np.nanmean(H[np.ix_(s, s)]))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return f"{100 * np.nanmean(H):4.0f}% ({100 * lo:.0f}-{100 * hi:.0f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--model", default="ridge", choices=("ridge", "neighbours", "kernel"))
    ap.add_argument("--brain", default="real", choices=("real", "noise", "clock"))
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    D, rows, own = load(a.data), [], {}
    for x, A in D.items():
        for y, B in D.items():
            if A["driver"] == B["driver"] and x != y:
                continue
            i, j = match(A["t"], B["t"]) if x != y else (np.arange(len(A["t"])),) * 2
            if len(i) < MIN:
                continue
            n = len(i)
            for g, target in enumerate(a.targets):
                rng = np.random.default_rng([*x.encode()[:12], *y.encode()[:12], g])
                Z = {"real": A["regions"][i], "noise": rng.normal(size=(n, 20)),
                     "clock": np.column_stack([A["t"][i], A["t"][i] ** 2])}[a.brain]
                v = B[target][j]
                mixed, blocks = np.array_split(rng.permutation(n), FOLDS), np.array_split(np.arange(n), FOLDS)
                S = np.stack([rng.permutation(v) for _ in range(DRAWS)], 1)
                R = np.stack([np.roll(v, k) for k in rng.integers(n // 10, n - n // 10, DRAWS)], 1)
                m = r2(a.model, Z, np.column_stack([v, S, R]), mixed)
                b = r2(a.model, Z, np.column_stack([v, S]), blocks)
                p = lambda null, real: (1 + (null >= real).sum()) / (1 + DRAWS)
                row = {"a": x, "b": y, "target": target, "n": n, "r2": m[0], "standard": p(m[1:1 + DRAWS], m[0]) < .05,
                       "blocked": p(b[1:], b[0]) < .05, "circular": p(m[1 + DRAWS:], m[0]) < .05}
                rows.append(row)
                if x != y and a.brain == "real":
                    o = r2(a.model, B["regions"][j], v[:, None], mixed)[0]
                    own.setdefault((target, y), []).append((x, o, m[0]))
    tag = f"{a.data}_{a.model}_{a.brain}{a.tag}"
    out = HERE.parent / "results"
    with open(out / f"stress_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    L = [f"[{tag}] {len(D)} sessions, {len({d['driver'] for d in D.values()})} drivers"]
    for target in a.targets:
        W = [r for r in rows if r["target"] == target and r["a"] != r["b"]]
        G = [r for r in rows if r["target"] == target and r["a"] == r["b"]]
        L.append(f"  {target:13s} WRONG {len(W):4d} pairs  " + "   ".join(f"{t} {share(W, t)}" for t in TESTS))
        if a.brain == "real":
            L.append(f"  {target:13s} right {len(G):4d}        " + "   ".join(
                f"{t} {100 * np.mean([r[t] for r in G]):4.0f}%" for t in TESTS))
            hit, false = [], []
            for (tg, y), q in own.items():
                if tg == target and len(q) >= 19:
                    hit.append((1 + sum(w >= o for _, o, w in q)) / (1 + len(q)) < .05)
                    r = np.array([w for *_, w in q])
                    false += [(1 + (np.delete(r, c) >= r[c]).sum()) / len(r) < .05 for c in range(len(r))]
            if hit:
                L.append(f"  {target:13s} own-brain test: right drivers {100 * np.mean(hit):.0f}% of {len(hit)}, "
                         f"false alarms {100 * np.mean(false):.0f}%")
    (out / f"stress_{tag}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

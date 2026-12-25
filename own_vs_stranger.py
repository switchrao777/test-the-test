"""The fix being tested: a person's own signal must beat strangers' signals on the same data.

Every test in wrong_brain/ and wrong_wristband/ asks "better than shuffled?". Slow drift alone is
better than shuffled. This asks "better than a stranger?", which slow drift alone is not.

Rules, fixed on 24 Dec 2026 before the first run:
  1. For person B and every stranger A: R2 of B's own signal minus R2 of A's signal, for the same
     outcomes of B, the same matched time points and the same random folds. B's score is the mean
     over strangers.
  2. One p value per dataset: one-sided Wilcoxon signed-rank test over people (sessions of one
     driver are averaged first).
  3. False alarms: the same test with a stranger, picked at random for every B, standing in for
     B's own signal and compared with the other strangers. 1000 repeats, about 5% expected.
  4. Added after the first run, because of its false alarms and not its result: the mean score
     gave 10% and 12% false alarms in two of ten settings. Strangers' R2 values are skewed by a
     few very bad ones, so a typical stranger beats the average stranger. "rank" scores B by the
     share of strangers beaten, minus one half, which has no such bias. Both are reported.

    python own_vs_stranger.py drivers data        # or: drivers confirm, drivers data_cbramod,
    python own_vs_stranger.py wristband ridge     #     drivers confirm_cbramod, wristband neighbours
    python own_vs_stranger.py mouse ridge         # opened only after the rank rule was fixed
    python own_vs_stranger.py weeks bikes         # the same for everyday tables, see wrong_weeks/fetch.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "wrong_brain")]
import wrong_driver  # noqa: E402
from stress import TARGETS, load, r2  # noqa: E402


def people(kind, which):
    """{session: (person, times, features, {target: values})}, the model, and the fewest points allowed."""
    if kind == "drivers":
        return ({k: (d["driver"], d["t"], d["regions"], {t: d[t] for t in TARGETS}) for k, d in load(which).items()},
                "ridge", wrong_driver.MIN)
    if kind == "mouse":
        wrong_driver.GAP, D = 0.5, {}
        for f in sorted((HERE / "wrong_mouse" / "data").glob("*.npz")):
            d = np.load(f)
            if np.isfinite(d["pupil"]).all() and d["pupil"].std() > 0 and np.isfinite(d["response"]).all():
                D[f.stem] = (str(d["mouse"]), d["t"], d["F"], {"response": d["response"], "pupil": d["pupil"]})
        return D, which, 100
    if kind == "weeks":                           # a piece of two weeks takes the place of a person
        wrong_driver.GAP, z = 0.5, np.load(HERE / "wrong_weeks" / "data" / f"{which}.npz")
        cut = {str(k): z["piece"] == k for k in np.unique(z["piece"])}
        return {k: (k, z["t"][m], z["F"][m], {str(z["outcome"]): z["y"][m]}) for k, m in cut.items()}, "ridge", 200
    wrong_driver.GAP = 300.0
    D = {f.stem: dict(np.load(f)) for f in sorted((HERE / "wrong_wristband" / "data").glob("*.npz"))}
    return {k: (k, d["t"], d["F"], {"log glucose": np.log(d["glucose"])}) for k, d in D.items()}, which, 500


def group_p(score, who):
    x = np.array([np.mean(score[who == w]) for w in np.unique(who)])
    return wilcoxon(x, alternative="greater").pvalue, int((x > 0).sum()), len(x)


def pairs(kind, which):
    """R2 of person b's own signal and of every stranger a's, on the same outcomes and folds. Kept in cache/."""
    f = HERE / "cache" / f"{kind}_{which}.npz"
    if f.exists():
        z = np.load(f)
        return z["who"], {t: (z["own " + t], z["far " + t]) for t in z["targets"]}
    D, model, least = people(kind, which)
    names, out = list(D), {}
    for target in next(iter(D.values()))[3]:
        own, far = np.full((len(names),) * 2, np.nan), np.full((len(names),) * 2, np.nan)
        for q, b in enumerate(names):
            who, tb, Fb, Yb = D[b]
            for k, a in enumerate(names):
                if D[a][0] == who:
                    continue
                i, j = wrong_driver.match(D[a][1], tb)
                if len(i) < least:
                    continue
                rng = np.random.default_rng([k, q])
                folds = np.array_split(rng.permutation(len(i)), wrong_driver.FOLDS)
                v = Yb[target][j][:, None]
                own[k, q], far[k, q] = r2(model, Fb[j], v, folds)[0], r2(model, D[a][2][i], v, folds)[0]
        out[target] = own, far
    f.parent.mkdir(exist_ok=True)
    who = np.array([D[b][0] for b in names])
    np.savez(f, who=who, names=names, targets=list(out), **{f"{n} {t}": m for t, v in out.items() for n, m in zip(("own", "far"), v)})
    return who, out


def main(kind, which):
    who, R = pairs(kind, which)
    N, L = len(who), [f"[{kind} {which}]"]
    for target, (own, far) in R.items():
        ok = np.isfinite(far)
        use = ok.sum(0) >= 5
        real = {"mean": np.array([np.mean((own - far)[ok[:, q], q]) if use[q] else np.nan for q in range(N)]),
                "rank": np.array([np.mean((own > far)[ok[:, q], q]) - 0.5 if use[q] else np.nan for q in range(N)])}
        rng, alarms = np.random.default_rng(0), []
        for _ in range(1000):                    # a stranger stands in for the person's own signal
            s = np.full((2, N), np.nan)
            for q in np.where(use)[0]:
                k = rng.choice(np.where(ok[:, q])[0])
                rest = np.delete(far[:, q], k)
                rest = rest[np.isfinite(rest)]
                s[:, q] = far[k, q] - rest.mean(), np.mean(far[k, q] > rest) - 0.5
            alarms.append([group_p(x[use], who[use])[0] < 0.05 for x in s])
        L.append(f"  {target:13s} R2: own {np.nanmean(own[:, use]):6.3f}, strangers {np.nanmean(far[:, use]):6.3f}")
        for k, (name, x) in enumerate(real.items()):
            p, wins, n = group_p(x[use], who[use])
            L.append(f"    {name}: own signal wins for {wins} of {n} people, p = {p:.5f}, false alarms {100 * np.mean(alarms, 0)[k]:.0f}%")
    (HERE / "results" / f"own_vs_stranger_{kind}_{which}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])

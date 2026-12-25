"""Impossible pairs for any table: can this signal really tell something about an individual?

    python impossible.py my_table.csv                     # columns: individual, time, outcome, and one or more signals
    python impossible.py my_table.csv --gap 30            # match time points at most this far apart

Each individual's signal is also paired with everybody else's outcomes, where a yes is a false alarm.
Three numbers come back:
  1. how often the usual test (random folds, better than shuffled) says yes to those impossible pairs,
  2. how often it says yes to people's own signals,
  3. whether people's own signals beat strangers' signals (rank test over individuals, own_vs_stranger.py).
Only the third one supports a claim, and only the first one says whether the usual test could.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent / "wrong_brain"))
import wrong_driver as w  # noqa: E402

LEAST_POINTS, LEAST_PEOPLE = 50, 6


def check(table, gap=None, draws=200, seed=0, pairs=False):
    """table: a data frame with the columns individual, time, outcome and at least one signal.
    pairs: also return every single pair, for a picture. Rows are outcomes, columns are signals."""
    signals = [c for c in table.columns if c not in ("individual", "time", "outcome")]
    if not {"individual", "time", "outcome"} <= set(table.columns) or not signals:
        raise ValueError("The table needs the columns individual, time, outcome, and at least one signal.")
    clean = table.dropna()
    people = {k: g.sort_values("time") for k, g in clean.groupby("individual") if len(g) >= LEAST_POINTS and g["outcome"].std() > 0}
    if len(people) < LEAST_PEOPLE:
        raise ValueError(f"At least {LEAST_PEOPLE} individuals with {LEAST_POINTS} complete rows each are needed. This table has {len(people)}.")
    D = [(g["time"].to_numpy(float) - g["time"].iloc[0], g[signals].to_numpy(float), g["outcome"].to_numpy(float)) for g in people.values()]
    w.GAP = gap or 2 * float(np.median(np.concatenate([np.diff(t) for t, _, _ in D])))
    n, own, far, yes = len(D), np.full((len(D),) * 2, np.nan), np.full((len(D),) * 2, np.nan), np.full((len(D),) * 2, np.nan)
    for b, (tb, Zb, y) in enumerate(D):
        for a, (ta, Za, _) in enumerate(D):
            i, j = w.match(ta, tb) if a != b else (np.arange(len(tb)),) * 2
            if len(i) < LEAST_POINTS or y[j].std() == 0:
                continue
            rng = np.random.default_rng([seed, a, b])
            folds = np.array_split(rng.permutation(len(j)), w.FOLDS)
            R = w.r2(Za[i], np.column_stack([y[j]] + [rng.permutation(y[j]) for _ in range(draws)]), folds)
            yes[a, b] = (1 + (R[1:] >= R[0]).sum()) / (1 + draws) < 0.05
            if a != b:
                far[a, b], own[a, b] = R[0], w.r2(Zb[j], y[j][:, None], folds)[0]
    off, ok = ~np.eye(n, dtype=bool), np.isfinite(far)
    use = ok.sum(0) >= LEAST_PEOPLE - 1
    if use.sum() < LEAST_PEOPLE:
        raise ValueError("Too few individuals overlap in time. Try a larger gap.")
    score = np.array([np.mean((own > far)[ok[:, b], b]) - 0.5 for b in np.where(use)[0]])
    p = float(wilcoxon(score, alternative="greater").pvalue) if np.any(score) else 1.0
    alarm, mine = float(np.nanmean(yes[off])), float(np.mean(np.diag(yes)))
    grid = lambda m, f: [[None if not np.isfinite(v) else f(v) for v in row] for row in m.T]
    every = {"pairs": {"people": [str(k) for k in people], "usual_test_yes": grid(yes, int),
                       "own_minus_stranger_r2": grid(own - far, lambda v: round(float(v), 3))}} if pairs else {}
    return {"individuals": n, "impossible_pairs": int(ok.sum()), "usual_test_false_alarms": round(alarm, 3), "usual_test_yes_to_own_signal": round(mine, 3),
            "own_beats_strangers": f"{int((score > 0).sum())} of {len(score)} individuals", "p_value": round(p, 5), "supported": bool(p < 0.05),
            "in_words": (f"The usual test says yes to {100 * alarm:.0f}% of impossible pairs (about 5% is sound), so "
                         f"{'its yes means little here' if alarm > 0.1 else 'it can be trusted here'}. People's own signals "
                         f"{'do' if p < 0.05 else 'do not reliably'} beat strangers' signals (p = {p:.2g})."), **every}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table")
    ap.add_argument("--gap", type=float)
    a = ap.parse_args()
    try:
        print(json.dumps(check(pd.read_csv(a.table), a.gap), indent=1))
    except ValueError as e:
        sys.exit(str(e))

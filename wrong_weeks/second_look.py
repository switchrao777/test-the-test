"""A second look at the five everyday tables, written separately from own_vs_stranger.py. Exploratory: done after
the first result was known.

  as it is                 the same question with other code (plain least squares instead of ridge)
  without the usual week   the average of the other pieces for that hour of the week is taken out of every column
                           first, which makes the test more sensitive to a link that the daily rhythm could hide

    python wrong_weeks/second_look.py traffic
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent


def r2(X, y, seed):
    fold, err = np.random.default_rng(seed).permutation(len(y)) % 5, np.zeros(len(y))
    X = np.c_[np.ones(len(y)), X]
    for k in range(5):
        new = fold == k
        err[new] = y[new] - X[new] @ np.linalg.lstsq(X[~new], y[~new], rcond=None)[0]
    return 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()


def compare(d, X):
    """For each piece, the share of other pieces whose signals predict it worse than its own do."""
    P, share, own, far = {k: g.set_index("t") for k, g in d.groupby("piece")}, [], [], []
    for b, B in P.items():
        won = []
        for a, A in P.items():
            hours = B.index.intersection(A.index)
            if a == b or len(hours) < 200:
                continue
            y = B.loc[hours, "y"].to_numpy()
            own.append(r2(B.loc[hours, X].to_numpy(), y, [b, a]))
            far.append(r2(A.loc[hours, X].to_numpy(), y, [b, a]))
            won.append(own[-1] > far[-1])
        if len(won) >= 5:
            share.append(np.mean(won) - 0.5)
    share = np.array(share)
    return (f"median R2 own {np.median(own):6.3f}, other weeks {np.median(far):6.3f}; the right weeks win in {(share > 0).sum()} of {len(share)} pieces, "
            f"p = {wilcoxon(share, alternative='greater').pvalue:.4f}")


def main(name):
    z = np.load(HERE / "data" / f"{name}.npz")
    X = [f"x{k}" for k in range(z["F"].shape[1])]
    d = pd.DataFrame(z["F"], columns=X).assign(y=z["y"], piece=z["piece"], t=z["t"])
    L, e, week = [f"{name:8s} as it is                 {compare(d, X)}"], d.copy(), d["t"] % 168
    for c in [*X, "y"]:
        every, mine = d.groupby(week)[c], d.groupby([d["piece"], week])[c]
        e[c] = d[c] - (every.transform("sum") - mine.transform("sum")) / (every.transform("count") - mine.transform("count"))
    L.append(f"{name:8s} without the usual week   {compare(e.dropna(), X)}")
    (HERE.parent / "results" / f"second_look_{name}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

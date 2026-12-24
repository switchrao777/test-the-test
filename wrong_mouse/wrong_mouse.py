"""Can one mouse's neurons "predict" another mouse's pupil and response time?

They cannot, so every test that says yes is a false alarm.

Rules, fixed on 24 Dec 2026 before the first run:
  1. All 39 sessions from 10 mice. Trial number stands in for time.
  2. Signal: spike counts of every recorded neuron in the 0.5 s before the stimulus, reduced to 20
     principal components from that session's activity alone.
  3. Outcomes: log response time, and pupil size in the same 0.5 s. Sessions without them are dropped.
  4. Mouse A's neurons are paired with mouse B's outcomes on the same trial number, only for
     different mice and at least 100 shared trials.
  5. Models, folds, nulls and p < 0.05 exactly as in wrong_brain/stress.py. The fix is
     own_vs_stranger.py with its rank score, unchanged, chosen before these data were opened.

    python wrong_mouse.py                    # also: --signal noise, --signal clock
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "wrong_brain")]
import own_vs_stranger  # noqa: E402
import wrong_driver  # noqa: E402
from stress import r2, share  # noqa: E402
from wrong_driver import DRAWS, FOLDS, TESTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ridge", choices=("ridge", "neighbours"))
    ap.add_argument("--signal", default="real", choices=("real", "noise", "clock"))
    a = ap.parse_args()
    D, _, least = own_vs_stranger.people("mouse", a.model)
    rows = []
    for x, (who, tx, F, _) in D.items():
        for y, (other, ty, _, Y) in D.items():
            if who == other and x != y:
                continue
            i, j = wrong_driver.match(tx, ty)
            if len(i) < least:
                continue
            for g, (target, v) in enumerate(Y.items()):
                n, rng = len(i), np.random.default_rng([int(x[:2]), int(y[:2]), g])
                Z = {"real": F[i], "noise": rng.normal(size=(n, 20)), "clock": np.column_stack([tx[i], tx[i] ** 2])}[a.signal]
                w = v[j]
                mixed, blocks = np.array_split(rng.permutation(n), FOLDS), np.array_split(np.arange(n), FOLDS)
                S = np.stack([rng.permutation(w) for _ in range(DRAWS)], 1)
                R = np.stack([np.roll(w, k) for k in rng.integers(n // 10, n - n // 10, DRAWS)], 1)
                m, b = r2(a.model, Z, np.column_stack([w, S, R]), mixed), r2(a.model, Z, np.column_stack([w, S]), blocks)
                p = lambda null, real: (1 + (null >= real).sum()) / (1 + DRAWS)
                rows.append({"a": who[:3] + x, "b": other[:3] + y, "target": target, "n": n, "r2": m[0],
                             "standard": p(m[1:1 + DRAWS], m[0]) < .05, "blocked": p(b[1:], b[0]) < .05,
                             "circular": p(m[1 + DRAWS:], m[0]) < .05})
    tag, out = f"mouse_{a.model}_{a.signal}", HERE.parent / "results"
    with open(out / f"{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    L = [f"[{tag}] {len(D)} sessions, {len({d[0] for d in D.values()})} mice"]
    for target in dict.fromkeys(r["target"] for r in rows):
        W = [r for r in rows if r["target"] == target and r["a"] != r["b"]]
        G = [r for r in rows if r["target"] == target and r["a"] == r["b"]]
        L.append(f"  {target:10s} WRONG mouse {len(W):4d} pairs  " + "   ".join(f"{t} {share(W, t)}" for t in TESTS)
                 + f"   median R2 {np.median([r['r2'] for r in W]):.3f}")
        L.append(f"  {target:10s} right mouse {len(G):4d}        " + "   ".join(f"{t} {100 * np.mean([r[t] for r in G]):4.0f}%" for t in TESTS)
                 + f"   median R2 {np.median([r['r2'] for r in G]):.3f}")
    (out / f"{tag}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

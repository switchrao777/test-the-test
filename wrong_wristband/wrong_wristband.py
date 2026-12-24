"""Can a stranger's wristband "predict" your blood sugar?

It cannot, so every test that says yes is a false alarm. This is the wrong-driver test again on
a different field, sensor, lab and target.

Rules, fixed on 24 Dec 2026 before the first run:
  1. Every glucose reading (one per 5 minutes) with a complete wristband in the 10 minutes before.
  2. Features: mean and spread of heart rate, skin temperature and skin conductance over those
     10 minutes (6 numbers). Target: log glucose.
  3. Person A's wristband is paired with person B's glucose at the same clock time on the same day
     of the study, one to one, at most 5 minutes apart. Pairs under 500 readings are dropped.
  4. Models, folds, nulls and p < 0.05 exactly as in wrong_brain/stress.py.
  5. Controls: random numbers instead of a wristband (must give about 5%), and a clock (time of
     day as sine and cosine, plus study time) instead of a wristband.

    python wrong_wristband.py --model ridge
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wrong_brain"))
import wrong_driver  # noqa: E402
from stress import r2, share  # noqa: E402
from wrong_driver import DRAWS, FOLDS, TESTS  # noqa: E402

wrong_driver.GAP = 300.0
MIN = 500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ridge", choices=("ridge", "neighbours"))
    ap.add_argument("--wristband", default="real", choices=("real", "noise", "clock"))
    a = ap.parse_args()
    D, rows = {f.stem: dict(np.load(f)) for f in sorted((HERE / "data").glob("*.npz"))}, []
    for x, A in D.items():
        for y, B in D.items():
            i, j = wrong_driver.match(A["t"], B["t"]) if x != y else (np.arange(len(A["t"])),) * 2
            if len(i) < MIN:
                continue
            n, rng, day = len(i), np.random.default_rng([int(x), int(y)]), 2 * np.pi * A["t"][i] / 86400
            Z = {"real": A["F"][i], "noise": rng.normal(size=(n, 6)),
                 "clock": np.column_stack([np.sin(day), np.cos(day), A["t"][i], A["t"][i] ** 2])}[a.wristband]
            v = np.log(B["glucose"][j])
            mixed, blocks = np.array_split(rng.permutation(n), FOLDS), np.array_split(np.arange(n), FOLDS)
            S = np.stack([rng.permutation(v) for _ in range(DRAWS)], 1)
            R = np.stack([np.roll(v, k) for k in rng.integers(n // 10, n - n // 10, DRAWS)], 1)
            m, b = r2(a.model, Z, np.column_stack([v, S, R]), mixed), r2(a.model, Z, np.column_stack([v, S]), blocks)
            p = lambda null, real: (1 + (null >= real).sum()) / (1 + DRAWS)
            rows.append({"a": x, "b": y, "target": "log glucose", "n": n, "r2": m[0],
                         "standard": p(m[1:1 + DRAWS], m[0]) < .05, "blocked": p(b[1:], b[0]) < .05,
                         "circular": p(m[1 + DRAWS:], m[0]) < .05})
    tag, out = f"wristband_{a.model}_{a.wristband}", HERE.parent / "results"
    with open(out / f"{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    W, G = [r for r in rows if r["a"] != r["b"]], [r for r in rows if r["a"] == r["b"]]
    L = [f"[{tag}] {len(D)} people",
         f"  WRONG person {len(W):3d} pairs  " + "   ".join(f"{t} {share(W, t)}" for t in TESTS)
         + f"   median R2 {np.median([r['r2'] for r in W]):.3f}",
         f"  right person {len(G):3d}        " + "   ".join(f"{t} {100 * np.mean([r[t] for r in G]):4.0f}%" for t in TESTS)
         + f"   median R2 {np.median([r['r2'] for r in G]):.3f}"]
    (out / f"{tag}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

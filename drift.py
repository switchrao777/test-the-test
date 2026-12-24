"""Why the usual test fails: false alarms against how slowly things drift. Simulated data only.

Signal (20 numbers per time point) and outcome are made separately, so every yes is a false
alarm. Each is a random process that forgets its past over a chosen number of samples.

    python drift.py
"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "wrong_brain"))
from wrong_driver import TESTS, tests  # noqa: E402

N, MEMORY, REPEATS = 360, (0, 1, 3, 10, 30, 100, 300), 200     # 360 points is the size of a driving session


def drift(rng, n, cols, memory):
    a = np.exp(-1 / memory) if memory else 0.0
    x = np.empty((n, cols))
    x[0] = rng.normal(size=cols)
    for k in range(1, n):
        x[k] = a * x[k - 1] + np.sqrt(1 - a * a) * rng.normal(size=cols)
    return x


def one(job):
    memory, seed = job
    rng = np.random.default_rng([memory, seed])
    r = tests(drift(rng, N, 20, memory), drift(rng, N, 1, memory)[:, 0], rng)
    return memory, [r[t] < 0.05 for t in TESTS]


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        got = list(pool.map(one, [(m, s) for m in MEMORY for s in range(REPEATS)], chunksize=10))
    rows = [(m, *(100 * np.mean([g[1] for g in got if g[0] == m], 0))) for m in MEMORY]
    with open(HERE / "results" / "drift.csv", "w", newline="") as f:
        csv.writer(f).writerows([("memory_in_samples", *TESTS), *rows])
    print(f"simulated, {N} points, {REPEATS} repeats: false alarms (%) by memory in samples")
    print(f"{'memory':>8s}" + "".join(f"{t:>10s}" for t in TESTS))
    for r in rows:
        print(f"{r[0]:8d}" + "".join(f"{v:10.0f}" for v in r[1:]))

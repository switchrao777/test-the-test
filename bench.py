"""How often does each way of working sign off on a wrong decode? No language model involved.

    python bench.py --archives 300

Each archive has a manual that is right or wrong in one field. A worker starts from the
manual, tries nearby formats when something fails, and either signs off on one or gives up.

  trust    sign off on the first format whose checks all pass
  gate     the same, but every field must also be proven (see checks.certify)

Both get the same random handful of checks, because a real scientist or agent never has the
full list. The question is what happens when the handful is not good enough.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from checks import CHECKS, certify, run
from forge import archive, neighbours

SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 9)


def candidates(manual):
    """The manual first, then every format one step away, then two steps."""
    seen, layer = [manual], [manual]
    for _ in range(2):
        layer = [s for c in layer for _, s in neighbours(c) if s not in seen]
        layer = list(dict.fromkeys(layer))
        seen += layer
    return seen


def work(a, names, gate):
    for s in candidates(a.manual):
        if all(run(n, a.blob, s, a.trials) for n in names):
            if not gate or not certify(a.blob, s, a.trials, names)["unproven"]:
                return "right" if s == a.truth else "wrong"
            if gate:
                return "asked for help"
    return "asked for help"


def one(seed):
    a, rng = archive(seed), np.random.default_rng(10_000 + seed)
    rows = []
    for size in SIZES:
        names = list(rng.choice(list(CHECKS), size, replace=False))
        for gate in (False, True):
            rows.append((seed, a.wrong, size, "gate" if gate else "trust", work(a, names, gate)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    with ProcessPoolExecutor() as pool:
        rows = [r for part in pool.map(one, range(args.archives), chunksize=4) for r in part]
    args.out.mkdir(exist_ok=True)
    with open(args.out / "bench.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "manual_error", "checks", "worker", "outcome"])
        w.writerows(rows)
    print(f"{args.archives} archives\n{'checks':>6s}" + "".join(
        f"{w + ': right':>15s}{'wrong':>8s}{'help':>8s}" for w in ("trust", "gate")))
    for size in SIZES:
        line = f"{size:6d}"
        for w in ("trust", "gate"):
            o = [r[4] for r in rows if r[2] == size and r[3] == w]
            line += "".join(f"{100 * np.mean([x == k for x in o]):{n}.0f}%" for k, n in
                            (("right", 14), ("wrong", 7), ("asked for help", 7)))
        print(line)


if __name__ == "__main__":
    main()

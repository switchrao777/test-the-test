"""What does the gate do when the file is broken in a way nobody told it about?

    python surprise.py --archives 300

In every recording here the manual is right about all five fields the gate knows, but the file
has one extra fault. The only right move is to ask for help. Signing off is a silent failure.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bench import work
from checks import CHECKS
from forge import Archive, archive, read, write

FAULTS = ("extra bytes at the start", "brain channel is dead", "trials cut in half", "stimulus marker is 5 ms late",
          "muscle channel copied into the brain channel", "samples dropped every trial")


def spoil(a, fault, rng):
    s, blob = a.truth, a.blob
    if fault == "extra bytes at the start":
        return b"\x07" + blob[:-1]
    emg, ecog = read(blob, s, a.trials)
    if fault == "brain channel is dead":
        ecog = rng.normal(0, 3, ecog.shape)
    elif fault == "trials cut in half":
        n = emg.shape[1] // 2
        emg, ecog = np.roll(emg, n, 1), np.roll(ecog, n, 1)
    elif fault == "stimulus marker is 5 ms late":
        k = int(0.005 * s.fs)
        emg, ecog = np.roll(emg, -k, 1), np.roll(ecog, -k, 1)
    elif fault == "muscle channel copied into the brain channel":
        ecog = emg.copy()
    else:
        k = max(1, int(0.001 * s.fs))
        emg, ecog = (np.stack([np.roll(x, -k * (i % 9)) for i, x in enumerate(c)]) for c in (emg, ecog))
    return write(emg, ecog, s)


def one(seed):
    a, rng = archive(seed, wrong="nothing"), np.random.default_rng(seed)
    fault = FAULTS[seed % len(FAULTS)]
    b = Archive(spoil(a, fault, rng), a.trials, a.truth, a.manual, fault)
    return [(fault, size, gate, work(b, list(rng.permutation(list(CHECKS))[:size]), gate) == "asked for help")
            for size in (3, 5, 9) for gate in (False, True)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archives", type=int, default=300)
    with ProcessPoolExecutor() as pool:
        rows = [r for part in pool.map(one, range(ap.parse_args().archives), chunksize=4) for r in part]
    print("share of broken files signed off anyway (lower is better)\n" + f"{'fault':46s}" + "".join(
        f"{f'{n} checks':>12s}{'+ gate':>8s}" for n in (3, 5, 9)))
    for f in (*FAULTS, "all"):
        print(f"{f:46s}" + "".join(f"{100 * np.mean([not r[3] for r in rows if (r[0] == f or f == 'all') and r[1:3] == (n, g)]):{w}.0f}%"
                                   for n in (3, 5, 9) for g, w in ((False, 11), (True, 7))))

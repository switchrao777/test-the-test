"""One driving session to a small table: brain rhythms just before each lane drift, and how
long the driver took to react. Reads EEGLAB files. Run with python -I; it needs no other file.

    python -I extract.py session.set out.npz [windows.npz]

With a third path it also saves the 3 s signals themselves, at 200 Hz.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
REGIONS = {"front": "FP1 FP2 F7 F3 FZ F4 F8", "centre": "FC3 FCZ FC4 C3 CZ C4 CP3 CPZ CP4",
           "side": "FT7 FT8 T3 T4 TP7 TP8 T5 T6", "parietal": "P3 PZ P4", "back": "O1 OZ O2"}
BEFORE = 3.0                                     # seconds of brain activity before each drift


def main(src, dst, windows=None):
    E = loadmat(src, squeeze_me=True, struct_as_record=False)["EEG"]
    fs, n = float(E.srate), int(BEFORE * E.srate)
    x = np.memmap(Path(src).with_name(str(E.data)), "<f4", "r", shape=(int(E.nbchan), int(E.pnts)), order="F")
    names = [str(c.labels).upper() for c in np.atleast_1d(E.chanlocs)]
    ev = sorted((float(e.latency), str(e.type)) for e in E.event)
    f, win = np.fft.rfftfreq(n, 1 / fs), np.hanning(n)
    F, t, rt, W = [], [], [], []
    for (at, kind), (nxt, what) in zip(ev, ev[1:]):
        a = int(at) - n
        if kind not in ("251", "252") or what != "253" or a < 0:
            continue                             # keep drifts followed by a steering response
        y = np.asarray(x[:, a:a + n], float)
        y -= y.mean(1, keepdims=True)
        p = np.abs(np.fft.rfft(y * win)) ** 2
        if windows:
            W.append(resample_poly(y, 2, 5, axis=1).astype(np.float16))
        F.append([[np.log(p[c][(f >= lo) & (f < hi)].mean() + 1e-12) for lo, hi in BANDS.values()]
                  for c in range(len(names))])
        t.append(at / fs)
        rt.append((nxt - at) / fs)
    F = np.array(F)                              # drifts x channels x bands
    G = np.stack([F[:, [names.index(c) for c in r.split() if c in names]].mean(1)
                  for r in REGIONS.values()], 1)
    np.savez(dst, channels=F.reshape(len(F), -1), regions=G.reshape(len(G), -1), t=np.array(t), rt=np.array(rt))
    if windows:
        np.savez(windows, W=np.array(W), t=np.array(t), names=np.array(names))
    print(Path(src).stem, len(t), "drifts,", round((t[-1] - t[0]) / 60), "min, median reaction", round(float(np.median(rt)), 2), "s")


main(*sys.argv[1:4])

"""The wrong-driver test on a small neural network trained from scratch on the raw signal.

Rules, fixed on 24 Dec 2026 before the first run:
  1. Input: 30 channels, the 3 s before each drift, each channel standardised over the session,
     1 to 30 Hz.
  2. Network: 8 learned mixtures of channels, a learned 32-tap time filter for each (64 Hz),
     power, log, dropout 0.25, linear output. This is a compact "shallow ConvNet". The filters
     are applied in the frequency domain, which gives the same power and is much faster.
     Adam, learning rate 0.01, 20 epochs, batches of 64. Nothing is tuned.
  3. Every driver's reactions are paired with the driver's own brain and with two wrong brains
     picked by a fixed seed. Matching and folds as in wrong_driver.py.
  4. The real reactions and 19 shuffled copies each train their own network on the same folds.
     Significant means none of the 19 does as well (p = 0.05), so a sound test says yes to
     about 5% of wrong pairs. (Copies and filters were cut for speed after a trial on made-up
     data, before any real data was used.)

    python network.py windows_folder data
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from stress import TARGETS, load
from wrong_driver import FOLDS, HERE, MIN, match

COPIES, MIX, TAPS, FS, EPOCHS, BATCH = 19, 8, 32, 64, 20, 64
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def spectra(f):
    """Drifts x channels x frequencies (real and imaginary), from the 200 Hz windows."""
    W = np.load(f)["W"].astype(np.float32)
    W = (W - W.mean((0, 2), keepdims=True)) / (W.std((0, 2), keepdims=True) + 1e-6)
    X = np.fft.rfft(W * np.hanning(W.shape[2]), axis=2)
    hz = np.fft.rfftfreq(W.shape[2], 1 / 200)
    keep = (hz >= 1) & (hz <= 30)
    X = X[:, :, keep] / np.sqrt(W.shape[2])
    return np.stack([X.real, X.imag], 0).astype(np.float32), hz[keep]


def crossval(X, hz, Y, mixed, seed):
    """Out-of-fold R2 for every column of Y. All folds and columns train side by side."""
    n, m, c = len(Y), Y.shape[1], X.shape[2]
    g = torch.Generator().manual_seed(seed)
    draw = lambda *s: torch.randn(*s, generator=g).to(DEV)
    ang = 2 * np.pi * hz[None] * np.arange(TAPS)[:, None] / FS
    cos, sin = (torch.tensor(q, dtype=torch.float32, device=DEV) for q in (np.cos(ang), np.sin(ang)))
    X = torch.tensor(X, device=DEV)
    rng, size = np.random.default_rng(seed), min(n - len(f) for f in mixed)
    train = np.stack([rng.permutation(np.setdiff1d(np.arange(n), f))[:size] for f in mixed])
    Y = torch.tensor(Y, dtype=torch.float32, device=DEV)
    tr = torch.tensor(train, device=DEV)
    mu, sd = Y[tr].mean(1), Y[tr].std(1) + 1e-6                       # folds x columns
    S = (draw(FOLDS, m, MIX, c) / c ** 0.5).requires_grad_()
    T = (draw(FOLDS, m, MIX, TAPS) / TAPS ** 0.5).requires_grad_()
    V = torch.zeros(FOLDS, m, MIX, device=DEV, requires_grad=True)
    B = torch.zeros(FOLDS, m, device=DEV, requires_grad=True)
    opt = torch.optim.Adam([S, T, V, B], lr=0.01, weight_decay=1e-3)

    def net(idx, drop):                                               # idx: folds x trials
        x = X[:, idx]                                                 # 2 x folds x trials x channels x hz
        re = torch.einsum("fmkc,fbcw->fbmkw", S, x[0])
        im = torch.einsum("fmkc,fbcw->fbmkw", S, x[1])
        gain = (T @ cos) ** 2 + (T @ sin) ** 2                        # folds x columns x mix x hz
        h = torch.log(((re ** 2 + im ** 2) * gain[:, None]).mean(-1) + 1e-6)
        if drop:
            h = torch.nn.functional.dropout(h, 0.25)
        return (h * V[:, None]).sum(-1) + B[:, None]

    for _ in range(EPOCHS):
        order = torch.tensor(np.stack([rng.permutation(size) for _ in range(FOLDS)]), device=DEV)
        for k in range(0, size - BATCH // 2, BATCH):
            idx = torch.gather(tr, 1, order[:, k:k + BATCH])
            loss = ((net(idx, True) - (Y[idx] - mu[:, None]) / sd[:, None]) ** 2).mean(1).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    pred = np.empty((n, m), np.float32)
    with torch.no_grad():
        wide = max(len(f) for f in mixed)
        te = torch.tensor(np.stack([np.resize(f, wide) for f in mixed]), device=DEV)
        out = (net(te, False) * sd[:, None] + mu[:, None]).cpu().numpy()
    for f, o in zip(mixed, out):
        pred[f] = o[:len(f)]
    Y = Y.cpu().numpy()
    return 1 - ((Y - pred) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)


def main(windows, folder):
    D = load(folder)
    spec = {k: spectra(Path(windows) / f"{k}.npz") for k in D}
    names, rng0, rows = list(D), np.random.default_rng(0), []
    for b, B in D.items():
        far = [a for a in names if D[a]["driver"] != B["driver"] and len(match(D[a]["t"], B["t"])[0]) >= MIN]
        for a in [b, *rng0.choice(far, 2, replace=False)]:
            i, j = match(D[a]["t"], B["t"]) if a != b else (np.arange(len(B["t"])),) * 2
            n, X = len(i), spec[a][0][:, i]
            for g, target in enumerate(TARGETS):
                v, rng = B[target][j], np.random.default_rng([*str(a).encode()[:12], *b.encode()[:12], g])
                mixed = np.array_split(rng.permutation(n), FOLDS)
                Y = np.column_stack([v, *[rng.permutation(v) for _ in range(COPIES)]])
                r = crossval(X, spec[a][1], Y, mixed, int(rng.integers(2 ** 31)))
                rows.append({"brain": a, "reactions": b, "target": target, "n": n, "r2": r[0],
                             "standard": bool((r[1:] >= r[0]).sum() == 0)})
        print(b, len(rows), flush=True)
    out = HERE.parent / "results"
    with open(out / f"network_{folder}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    L = [f"[small network trained from scratch, {folder}] share of pairs called significant (5% expected if nothing is there)"]
    for target in TARGETS:
        for wrong in (True, False):
            q = [r for r in rows if r["target"] == target and (r["brain"] != r["reactions"]) == wrong]
            L.append(f"  {target:13s} {'WRONG' if wrong else 'right'} driver {len(q):3d} pairs   "
                     f"standard {100 * np.mean([r['standard'] for r in q]):3.0f}%   median R2 {np.median([r['r2'] for r in q]):.3f}")
    (out / f"network_{folder}.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:3])

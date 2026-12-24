"""Checks on a decoded recording, and the rule that decides which checks count.

The rule: a check is evidence about a field only if it passes on the proposed decode AND
fails on a copy with that field broken. A check that cannot fail proves nothing.
"""
import numpy as np

from forge import CHOICES, PRE_S, neighbours, read


def _peak_ms(x, fs, lo, hi):
    """Time of the largest average rectified value between lo and hi ms after the stimulus."""
    m = np.abs(x).mean(0)
    a, b = int((PRE_S + lo / 1e3) * fs), int((PRE_S + hi / 1e3) * fs) + 1
    return lo + 1e3 * m[a:b].argmax() / fs if b <= len(m) else np.nan


def _evoked(x, fs):
    n = int(PRE_S * fs)
    if x.shape[1] <= n:
        return np.nan
    return np.abs(x[:, n:n + int(0.02 * fs)]).mean() / (np.abs(x[:, :n]).mean() + 1e-9)


def _power(x, fs):
    x = x[:, :int(PRE_S * fs)]
    x = x - x.mean(1, keepdims=True)
    return np.fft.rfftfreq(x.shape[1], 1 / fs), (np.abs(np.fft.rfft(x * np.hanning(x.shape[1]))) ** 2).mean(0)


def right_size(emg, ecog, s):
    return emg.shape == ecog.shape and emg.shape[1] > 0


def no_missing(emg, ecog, s):
    return bool(np.isfinite(emg).all() and np.isfinite(ecog).all())


def reflex_timing(emg, ecog, s):
    """M-wave near 2 to 4 ms and H-reflex near 6 to 9 ms, the usual sanity check."""
    m, h = _peak_ms(emg, s.fs, 1.5, 5), _peak_ms(emg, s.fs, 5, 11)
    return bool(2 <= m <= 4 and 6 <= h <= 9)


def in_range(emg, ecog, s):
    return bool(np.mean(np.abs(np.concatenate([emg, ecog])) > 5000) < 0.01)


def muscle_responds(emg, ecog, s):
    return bool(_evoked(emg, s.fs) > 3)


def smooth_brain(emg, ecog, s):
    x = ecog - ecog.mean(1, keepdims=True)
    return bool((x[:, 1:] * x[:, :-1]).mean() / (x ** 2).mean() > 0.8)


def muscle_beats_brain(emg, ecog, s):
    return bool(_evoked(emg, s.fs) > 2 * _evoked(ecog, s.fs))


def brain_size(emg, ecog, s):
    return bool(30 < ecog[:, :int(PRE_S * s.fs)].std() < 400)


def mains_hum(emg, ecog, s):
    """Power-line hum is always at 60 Hz, so it exposes a wrong sampling rate."""
    f, p = _power(ecog, s.fs)
    ratio = p / np.convolve(np.pad(p, 5, "edge"), np.r_[np.ones(4), 0, 0, 0, np.ones(4)] / 8, "same")[5:-5]
    band = (f > 25) & (f < 130)
    return bool(abs(f[band][ratio[band].argmax()] - 60) <= 3)


CHECKS = {c.__name__: c for c in (right_size, no_missing, reflex_timing, in_range, muscle_responds,
                                  smooth_brain, muscle_beats_brain, brain_size, mains_hum)}


def run(name, blob, spec, trials):
    """One check on one decode. A check that crashes counts as failed."""
    try:
        with np.errstate(all="ignore"):
            return bool(CHECKS[name](*read(blob, spec, trials), spec))
    except (ValueError, IndexError):
        return False


def certify(blob, spec, trials, names):
    """Which fields of this decode have been proven, by which check, and which have not.

    Returns {"failed": [...], "proven": {field: check}, "unproven": [...]}.
    """
    passed = [n for n in names if run(n, blob, spec, trials)]
    broken = {}
    for field, s in neighbours(spec):
        caught = [n for n in passed if not run(n, blob, s, trials)]
        broken.setdefault(field, []).append(caught)
    proven = {f: v[0][0] for f, v in broken.items() if all(v)}
    return {"failed": [n for n in names if n not in passed], "proven": proven,
            "unproven": [f for f in CHOICES if f not in proven]}

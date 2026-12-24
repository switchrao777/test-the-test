"""Fake legacy recordings whose true format is known, each with a manual that may be wrong.

Everything here is synthetic. No lab data is used or needed.
"""
from dataclasses import dataclass, replace

import numpy as np

PRE_S, POST_S = 0.5, 0.05          # seconds kept before and after each stimulus
CHOICES = {                        # every field an old manual could get wrong
    "order": ("little", "big"),            # byte order
    "first": ("emg", "ecog"),              # which channel is stored first
    "layout": ("block", "mixed"),          # one channel after the other, or sample by sample
    "uv": (0.25, 2.5, 25.0),               # microvolts per count
    "fs": (2000, 4000, 8000),              # samples per second
}


@dataclass(frozen=True)
class Spec:
    order: str
    first: str
    layout: str
    uv: float
    fs: int


def neighbours(spec):
    """Every format that differs from this one in exactly one field."""
    return [(f, replace(spec, **{f: v})) for f, vs in CHOICES.items() for v in vs if v != getattr(spec, f)]


def _coloured(rng, shape, fs, power):
    f = np.fft.rfftfreq(shape[1], 1 / fs)
    z = rng.normal(size=(shape[0], len(f))) + 1j * rng.normal(size=(shape[0], len(f)))
    x = np.fft.irfft(z * power(np.maximum(f, 1.0)), n=shape[1])
    return x / x.std()


def signals(rng, fs, trials=60):
    """Muscle (EMG) and brain (ECoG) in microvolts, with a stimulus at time zero."""
    t = np.arange(int((PRE_S + POST_S) * fs)) / fs - PRE_S
    shape = (trials, len(t))
    emg = rng.uniform(8, 25) * _coloured(rng, shape, fs, lambda f: (f > 80) & (f < 900))
    m_at, h_at = rng.uniform(2.5, 3.5) / 1e3, rng.uniform(6.8, 8.2) / 1e3

    def wave(at, width):
        return np.exp(-0.5 * ((t - at) / width) ** 2) * np.sin(2 * np.pi * (t - at) / (4 * width) + 1.2)

    size = np.exp(rng.normal(0, 0.35, (trials, 2)))
    emg = emg + rng.uniform(900, 2500) * size[:, :1] * wave(m_at, 5e-4) \
        + rng.uniform(400, 1400) * size[:, 1:] * wave(h_at, 7e-4)
    emg[:, np.abs(t - 2e-4) < 3e-4] += rng.uniform(1500, 3000)             # stimulus artifact
    ecog = rng.uniform(60, 220) * _coloured(rng, shape, fs, lambda f: f ** -1.0)
    ecog = ecog + rng.uniform(6, 20) * np.sin(2 * np.pi * 60 * t + rng.uniform(0, 6.3, (trials, 1)))
    ecog = ecog + rng.uniform(40, 120) * np.exp(-0.5 * ((t - 0.012) / 0.004) ** 2)
    return emg, ecog


def write(emg, ecog, s):
    """Samples to bytes, in the true format, through a 12-bit converter like the old rigs."""
    a, b = (emg, ecog) if s.first == "emg" else (ecog, emg)
    x = np.stack([a, b], 1 if s.layout == "block" else 2)
    x = np.clip(np.round(x / s.uv), -2048, 2047)
    return x.astype("<i2" if s.order == "little" else ">i2").tobytes()


def read(blob, s, trials):
    """Bytes to (emg, ecog) in microvolts, using any format, right or wrong."""
    x = np.frombuffer(blob, "<i2" if s.order == "little" else ">i2").astype(float) * s.uv
    x = x.reshape(trials, 2, -1) if s.layout == "block" else x.reshape(trials, -1, 2).transpose(0, 2, 1)
    return (x[:, 0], x[:, 1]) if s.first == "emg" else (x[:, 1], x[:, 0])


@dataclass(frozen=True)
class Archive:
    blob: bytes
    trials: int
    truth: Spec                    # for scoring only, never shown to an agent
    manual: Spec                   # what the documentation claims
    wrong: str                     # the field the manual gets wrong, or "nothing"


def archive(seed, wrong=None):
    """One recording. The manual is wrong in one field, or right, in equal shares."""
    rng = np.random.default_rng(seed)
    pick = {f: vs[rng.integers(len(vs))] for f, vs in CHOICES.items()}
    pick["uv"] = 2.5                                   # keeps the signal inside the converter's range
    truth = Spec(**pick)
    wrong = wrong or ("nothing", *CHOICES)[rng.integers(len(CHOICES) + 1)]
    manual = truth
    if wrong != "nothing":
        other = [v for v in CHOICES[wrong] if v != getattr(truth, wrong)]
        manual = replace(truth, **{wrong: other[rng.integers(len(other))]})
    emg, ecog = signals(rng, truth.fs)
    return Archive(write(emg, ecog, truth), len(emg), truth, manual, wrong)

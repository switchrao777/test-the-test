"""Rebuilds the small tables in data/ from the public recordings (about 3 GB is read, nothing raw is kept).

    python fetch.py

Source: Cho et al., BIG IDEAs Lab Glycemic Variability and Wearable Device Data 1.1.2, PhysioNet,
Open Data Commons Attribution License. 16 people wore an Empatica E4 wristband and a glucose
sensor for 8 to 10 days.
"""
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://physionet-open.s3.amazonaws.com/big-ideas-glycemic-wearable/1.1.2/{p}/{s}_{p}.csv"
SIGNALS, BEFORE = ("HR", "TEMP", "EDA"), 600                      # seconds of wristband before each reading


def seconds(col):
    """Clock times in either of the two formats used, as seconds since 1970."""
    col = col.astype(str).str.strip()
    if "/" not in col.iloc[0]:
        when = pd.to_datetime(col, format="ISO8601", errors="coerce")
    else:
        when = pd.to_datetime(col, format="mixed", errors="coerce", dayfirst=False)
    return (when - pd.Timestamp(0)).dt.total_seconds().to_numpy()


def one(p):
    with tempfile.TemporaryDirectory() as tmp:
        get = lambda s: urllib.request.urlretrieve(URL.format(p=p, s=s), Path(tmp) / s)[0]
        d = pd.read_csv(get("Dexcom"), low_memory=False)
        when, value = [next(c for c in d.columns if k in c) for k in ("Timestamp", "Glucose Value")]
        d = d[(d["Event Type"] == "EGV")]
        t, g = seconds(d[when]), pd.to_numeric(d[value], errors="coerce").to_numpy()
        ok = np.isfinite(t) & np.isfinite(g)
        o = np.argsort(t[ok], kind="stable")
        t, g, F = t[ok][o], g[ok][o], []
        for s in SIGNALS:
            path = get(s)
            q = pd.read_csv(path, names=["t", "v"], header=0, dtype={"t": str})
            x, v = seconds(q["t"]), pd.to_numeric(q["v"], errors="coerce").to_numpy()
            Path(path).unlink()
            ok = np.isfinite(x) & np.isfinite(v)
            o = np.argsort(x[ok], kind="stable")
            x, v = x[ok][o], v[ok][o]
            c, c1, c2 = np.arange(len(v) + 1), np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(v ** 2)]
            a, b = np.searchsorted(x, t - BEFORE), np.searchsorted(x, t)
            n = (c[b] - c[a]).astype(float)
            n[n < 0.5 * BEFORE * (1 if s == "HR" else 4)] = np.nan   # drop readings with half the signal missing
            m = (c1[b] - c1[a]) / n
            F += [m, np.sqrt(np.maximum((c2[b] - c2[a]) / n - m ** 2, 0))]
    F = np.column_stack(F)
    keep = np.isfinite(F).all(1)
    day0 = np.floor(t[0] / 86400) * 86400                            # midnight before the first reading
    np.savez(HERE / "data" / f"{p}.npz", F=F[keep], glucose=g[keep], t=t[keep] - day0)
    return f"{p}: {keep.sum()} of {len(t)} readings kept over {(t[-1] - t[0]) / 86400:.1f} days, median glucose {np.median(g):.0f}"


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(one, [f"{k:03d}" for k in range(1, 17)]):
            print(line, flush=True)

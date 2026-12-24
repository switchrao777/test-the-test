"""Rebuilds the small tables in data/ from public recordings of single neurons (about 220 MB).

    python fetch.py

Source: Steinmetz et al. 2019, Nature (39 sessions, 10 mice, a visual decision task), in the
version prepared by Neuromatch Academy at osf.io. The files store Python objects, so they are read
with a loader that can build plain arrays and nothing else.
"""
import hashlib
import io
import pickle
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FILES = {"agvxh": "dd888b66b18cf23f", "uv3mw": "2bb8c0ef44beec8d", "ehmw2": "2da149af3bc70d22"}   # start of the SHA-256


class ArraysOnly(pickle.Unpickler):
    allowed = {("_codecs", "encode"), ("numpy", "ndarray"), ("numpy", "dtype"),
               *((f"numpy.{c}.multiarray", f) for c in ("core", "_core") for f in ("_reconstruct", "scalar"))}

    def find_class(self, module, name):
        if (module, name) not in self.allowed:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        return super().find_class(module, name)


def sessions(path):
    with zipfile.ZipFile(path) as z:
        f = io.BytesIO(z.read("dat.npy"))
    v = np.lib.format.read_magic(f)
    (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
    return list(ArraysOnly(f, encoding="latin1").load().ravel())


def table(s):
    """20 numbers per trial from the neurons, and two outcomes. Half a second before the stimulus."""
    x = np.sqrt(np.asarray(s["spks"])[:, :, :50].sum(2).T.astype(float))
    x = x[:, x.std(0) > 0]
    x = (x - x.mean(0)) / x.std(0)
    U, d, _ = np.linalg.svd(x, full_matrices=False)
    pupil = np.asarray(s["pupil"], float)[0, :, :50].mean(1)
    return {"F": U[:, :20] * d[:20], "t": np.arange(len(x), dtype=float), "mouse": str(s["mouse_name"]),
            "response": np.log(np.asarray(s["response_time"], float).ravel()), "pupil": pupil}


if __name__ == "__main__":
    (HERE / "data").mkdir(exist_ok=True)
    k = 0
    for key, want in FILES.items():
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.npz"
            urllib.request.urlretrieve(f"https://osf.io/{key}/download", p)
            if not hashlib.sha256(p.read_bytes()).hexdigest().startswith(want):
                raise SystemExit(f"{key} failed its checksum")
            for s in sessions(p):
                d = table(s)
                np.savez(HERE / "data" / f"{k:02d}_{d['mouse']}.npz", **d)
                k += 1
    D = [np.load(f) for f in sorted((HERE / "data").glob("*.npz"))]
    print(len(D), "sessions,", len({str(d["mouse"]) for d in D}), "mice,", sum(len(d["t"]) for d in D), "trials; sessions with a usable pupil:",
          sum(np.isfinite(d["pupil"]).all() and d["pupil"].std() > 0 for d in D), "| usable response time:", sum(np.isfinite(d["response"]).all() for d in D))

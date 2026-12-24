"""Rebuilds the small tables in data/ and confirm/ from the public recordings.

    python fetch.py                       # needs about 5 GB free while it runs
    python fetch.py --windows raw         # also keeps the 3 s signals that foundation.py and network.py use

Source: Cao et al. 2019, Scientific Data 6:19, files at doi.org/10.6084/m9.figshare.7666055.
The figshare page names no license, so the tables are not stored in this repository.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "https://api.figshare.com/v2/articles/7666055/files?page_size=100"


def one(job):
    """Download one session, check it, make its table, and keep nothing else."""
    f, folder, windows = job
    name = f["name"].split(".")[0]
    dst = HERE / folder / f"{name}.npz"
    raw = Path(windows) / folder / f"{name}.npz" if windows else None
    if dst.exists() and (raw is None or raw.exists()):
        return f"{name} already here"
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "a.zip"
        urllib.request.urlretrieve(f["download_url"], z)
        if hashlib.md5(z.read_bytes()).hexdigest() != f["computed_md5"]:
            return f"{name} FAILED its checksum, run again"
        with zipfile.ZipFile(z) as q:
            q.extractall(Path(tmp) / "x")
        z.unlink()
        src = next(p for p in (Path(tmp) / "x").rglob("*.set") if p.is_file() and "__MACOSX" not in str(p))
        said = subprocess.run([sys.executable, "-I", HERE / "extract.py", src, dst, *([raw] if raw else [])],
                              capture_output=True, text=True)
        return said.stdout.strip() or f"{name} FAILED: {said.stderr[-300:]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows")
    a = ap.parse_args()
    files = sorted((f for f in json.load(urllib.request.urlopen(API)) if f["name"].startswith("s")), key=lambda f: f["name"])
    seen, jobs = set(), []
    for f in files:                              # first session of each driver, then the rest
        folder = "confirm" if f["name"][:3] in seen else "data"
        seen.add(f["name"][:3])
        jobs.append((f, folder, a.windows))
        (HERE / folder).mkdir(exist_ok=True)
        if a.windows:
            (Path(a.windows) / folder).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(one, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()

"""Runs an analysis that an agent handed in on tables the agent has never seen.

The code comes from a language model, so it runs in macOS's own sandbox: no network, no reading of your files, no
writing outside a temporary folder, and a time limit.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.stats import binom

PROFILE = """(version 1)
(deny default)
(allow process-exec process-fork sysctl-read file-read-metadata)
(allow file-read* (literal "/") (subpath "/usr") (subpath "/System") (subpath "/opt/homebrew") (subpath "/Library/Frameworks")
                  (subpath "/private/var/db/timezone") (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random")
                  (subpath "{venv}") (subpath "{room}"))
(allow file-write* (subpath "{room}") (literal "/dev/null"))
"""
RUNNER = """import json, sys, warnings
warnings.filterwarnings("ignore")
import pandas as pd
def number(x):
    x = float(x)
    if x != x:
        raise ValueError("not a number")
    return max(-1e300, min(1e300, x))
scope, out, answer = {"__name__": "analysis"}, [], number if sys.argv[1] == "score" else bool
try:
    exec(compile(open("analysis.py").read(), "analysis.py", "exec"), scope)
    for name in json.load(open("tables.json")):
        try:
            out.append(answer(scope[sys.argv[1]](pd.read_csv(name))))
        except Exception as e:
            out.append(f"{type(e).__name__}: {e}"[:200])
except Exception as e:
    out = f"{type(e).__name__}: {e}"[:200]
open("answers.json", "w").write(json.dumps(out))
"""


def run(code, tables, seconds=100, name="analyse"):
    """One True or False per table from analyse(), or one number from score(), or the error message. A string if the code did not run at all."""
    with tempfile.TemporaryDirectory() as room:
        room = Path(room).resolve()
        for k, t in enumerate(tables):
            (room / f"{k}.csv").write_text(t)
        (room / "tables.json").write_text(json.dumps([f"{k}.csv" for k in range(len(tables))]))
        (room / "analysis.py").write_text(code)
        (room / "runner.py").write_text(RUNNER)
        rules = PROFILE.format(venv=Path(sys.prefix).resolve(), room=room)
        env = {"PATH": "/usr/bin:/bin", "HOME": str(room), "TMPDIR": str(room), "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
               "LOKY_MAX_CPU_COUNT": "1", "PYTHONDONTWRITEBYTECODE": "1",
               "__CF_USER_TEXT_ENCODING": f"{os.getuid():#x}:0:0"}      # without it macOS looks up the user at the start, and in the sandbox that can wait for ever
        try:
            subprocess.run(["/usr/bin/sandbox-exec", "-p", rules, os.path.join(sys.prefix, "bin", "python"), "-I", "runner.py", name], cwd=room, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=seconds)
        except subprocess.TimeoutExpired:
            return "took too long"
        answers = room / "answers.json"
        return json.loads(answers.read_text()) if answers.exists() else "stopped without an answer"


def stands(yes, n):
    """Is the number of yes to strangers still in line with a sound test, which is wrong 5% of the time?"""
    return bool(binom.sf(yes - 1, n, 0.05) > 0.05)


def place(own, far):
    """Where the real one comes among the strangers: 1 if it scores higher than all of them. own[k] and far[k] are scores on the
    same rows, because many scores grow with the size of the table. A tie or a failed score counts for the stranger."""
    ok = lambda x: isinstance(x, float)
    return 1 + sum(not (ok(o) and ok(f) and o > f) for o, f in zip(own, far, strict=True))


def chance(places, n):
    """How likely it is that places drawn at random from 1 to n + 1, one for each driver, add up to this or less.
    n is the number of strangers, or one number for each driver."""
    p = np.ones(1)
    for m in [n] * len(places) if isinstance(n, int) else n:
        p = np.convolve(p, np.full(m + 1, 1 / (m + 1)))
    return float(p[:sum(places) - len(places) + 1].sum())

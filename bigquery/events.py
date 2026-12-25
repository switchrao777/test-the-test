"""Puts the three public recordings into one long table for BigQuery (events.csv, not stored in git).

    python bigquery/events.py        # needs the data folders made by the fetch.py scripts
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from own_vs_stranger import people  # noqa: E402

STEP = {"drivers": 30, "wristband": 300, "mouse": 1}                    # one row per 30 s, 5 minutes, or trial


def main():
    parts = []
    for kind, which in (("drivers", "data"), ("wristband", "ridge"), ("mouse", "ridge")):
        for session, (who, t, F, Y) in people(kind, which)[0].items():
            for name, y in Y.items():
                g = pd.DataFrame(np.column_stack([F, y])).groupby(np.floor(np.asarray(t, float) / STEP[kind]).astype(int)).mean()
                k = g.shape[1] - 1
                parts.append(pd.DataFrame({"recording": kind, "outcome_name": name, "person": who, "session": session, "slot": np.repeat(g.index, k),
                                           "feature": np.tile(np.arange(k), len(g)), "signal": g.iloc[:, :k].to_numpy().ravel().round(5),
                                           "outcome": np.repeat(g[k].to_numpy(), k).round(5)}))
    T = pd.concat(parts, ignore_index=True)
    T.to_csv(HERE / "events.csv", index=False)
    print(f"{len(T):,} rows, {T.session.nunique()} sessions, {(HERE / 'events.csv').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

"""Five everyday tables from the UCI repository, cut into pieces of two weeks.

Is the problem special to brains and bodies? Here the signal is the weather or the sensors in a house, and the
outcome is bike rentals, power use, traffic or air pollution. The "stranger" is the same place in other weeks. Two
pieces share the hour of the day and the day of the week, and nothing else.

Rules, fixed on 24 Dec 2026 before anything was computed (the files had only been opened to read their formats):
  1. The datasets: every one that UCI lists with metadata, has regression as a task and a named numeric outcome,
     and gives the date and time of each row for one place, hourly or finer, over at least four months. On this
     day these are five.
  2. Signals: every numeric feature that UCI names, without calendar columns. Outcome: the first one it names.
  3. Hourly means. Pieces of 14 days from the first Monday at midnight, with 7 days left out between them. A piece
     needs 200 complete hours. At most 30 pieces, evenly spread.
  4. The usual test, the checks and the fix stay as they are (what_gets_past.py and own_vs_stranger.py, ridge).
     A piece takes the place of a person.
  5. Predictions: the usual test says yes to more than half of the impossible pairs in all five. Shuffling lets
     through at least 90% of these false claims, and one stranger less than half. Ranking against strangers gives at
     most 8% false alarms in all five, and finds the real effect in at least four.
Result: all but the last came true. The usual test says yes to 83 to 100% of the impossible pairs, shuffling lets
through 93 to 95% of these claims and one stranger 0 to 17%, and ranking gives 2 to 6% false alarms. But the
right weeks beat other weeks in three tables only (bikes, home, air). For traffic and power they do not.

    python wrong_weeks/fetch.py          # then: python what_gets_past.py weeks bikes, and so on
"""
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
iso = lambda d, col, form=None: pd.to_datetime(d[col], format=form)
TABLES = {                      # UCI number, how to read the time, outcome, columns that are not signals
    "bikes": (275, lambda d: iso(d, "dteday") + pd.to_timedelta(d["hr"], unit="h"), "cnt",
              ["instant", "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit", "casual", "registered"]),
    "home": (374, lambda d: iso(d, "date", "%Y-%m-%d%H:%M:%S"), "Appliances", []),
    "air": (381, lambda d: pd.to_datetime(d[["year", "month", "day", "hour"]]), "pm2.5", ["No", "year", "month", "day", "hour"]),
    "traffic": (492, lambda d: iso(d, "date_time"), "traffic_volume", []),
    "power": (849, lambda d: iso(d, "DateTime", "%m/%d/%Y %H:%M"), "Zone 1 Power Consumption", ["Zone 2  Power Consumption", "Zone 3  Power Consumption"]),
}
LENGTH, EVERY, LEAST, MOST = 14 * 24, 21 * 24, 200, 30          # hours, hours, hours, pieces


def pieces(name):
    number, when, outcome, drop = TABLES[name]
    raw = HERE / "data" / f"{number}.csv"
    if not raw.exists():
        raw.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(f"https://archive.ics.uci.edu/static/public/{number}/data.csv", raw)
    d = pd.read_csv(raw)
    d.index = when(d).dt.floor("h")
    d = d.drop(columns=drop).select_dtypes("number").groupby(level=0).mean().dropna()
    first = d.index[0].normalize()
    first += pd.Timedelta(days=(7 - first.weekday()) % 7)
    if first < d.index[0]:
        first += pd.Timedelta(days=7)
    hour = ((d.index - first) / pd.Timedelta(hours=1)).to_numpy().round().astype(int)
    piece, t = hour // EVERY, hour % EVERY
    keep = [k for k in np.unique(piece[hour >= 0]) if ((piece == k) & (t < LENGTH)).sum() >= LEAST]
    keep = [keep[i] for i in np.unique(np.linspace(0, len(keep) - 1, min(MOST, len(keep))).round().astype(int))]
    m = np.isin(piece, keep) & (t < LENGTH)
    F = d.drop(columns=outcome)
    np.savez(HERE / "data" / f"{name}.npz", piece=piece[m], t=t[m], F=F.to_numpy(float)[m], y=d[outcome].to_numpy(float)[m], outcome=outcome,
             names=np.array(list(F.columns)))
    print(f"{name:8s} {len(keep):2d} pieces, {m.sum()} hours, {F.shape[1]} signals: {', '.join(F.columns[:6])}{' ...' if F.shape[1] > 6 else ''}; "
          f"outcome {outcome}; {d.index[0]:%d %b %Y} to {d.index[-1]:%d %b %Y}; first piece starts {first:%A %d %b %Y}")


if __name__ == "__main__":
    for name in TABLES:
        pieces(name)

"""Second looks at our own numbers. Takes about a minute and needs the public driving data (wrong_brain/fetch.py).

    python recheck.py > results/recheck.txt

1. The tool on 200 made-up tables in which everything only drifts. How often does it support a claim that is false?
2. The 35 new recordings of sharper.py again, by code that shares nothing with it and with plain R2 instead of the agents' functions.
   Does it find the same strangers, and are the same drivers easy or hard?
3. The public data holds one recording twice (s04_051130m and s05_051120m). What changes without the copy?
4. How the totals in the README add up.
"""
import csv
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "wrong_brain")]
COPY = "s04_051130m"


def rows(name):
    with open(HERE / "results" / name) as f:
        return list(csv.DictReader(f))


def made_up(seed):
    import impossible
    from test_all import drifting
    d = impossible.check(drifting(False, people=12, n=200, seed=seed), draws=39)
    return d["supported"], d["usual_test_false_alarms"]


def pair(a, b):
    """Events of two drivers at most 30 s apart, one to one, in order."""
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= 30:
            out.append((i, j))
            i, j = i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return np.array(out, int).reshape(-1, 2).T


def r2(X, v):
    Z = np.column_stack([np.ones(len(v)), X])
    e = v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    return 1 - e @ e / ((v - v.mean()) ** 2).sum()


def second_program():
    old, new = (sorted((HERE / "wrong_brain" / d).glob("*.npz")) for d in ("data", "confirm"))
    raw = {f.stem: dict(np.load(f)) for f in [*old, *new] if f.stem != COPY}
    brain = {k: np.stack([d["regions"][:, q::4].mean(1) for q in range(4)], 1) for k, d in raw.items()}
    time, reaction = {k: d["t"] - d["t"][0] for k, d in raw.items()}, {k: rankdata(d["rt"], "ordinal") for k, d in raw.items()}
    lost, many = [], []
    for b in (f.stem for f in new):
        own = []
        for a in raw:
            if a[:3] == b[:3]:                              # the same person
                continue
            i, j = pair(time[a], time[b])
            if len(i) >= 100:
                own.append(r2(brain[a][i], reaction[b][j]) >= r2(brain[b][j], reaction[b][j]))
        lost.append(sum(own)), many.append(len(own))
    kept = [(x + 1) / (n + 1) <= 0.05 for x, n in zip(lost, many)]
    theirs = {}
    for r in rows("sharper_new.csv"):
        theirs.setdefault((r["model"], r["table"]), {})[int(r["recording"])] = int(r["place_own"]) - 1, int(r["strangers_own"])
    same = all(q[k][1] == n for q in theirs.values() for k, n in enumerate(many))
    rho = [spearmanr(lost, [q[k][0] for k in range(len(lost))])[0] for q in theirs.values()]
    print(f"2. Plain R2 keeps {sum(kept)} of {len(kept)} new recordings. The number of strangers per recording is {'the same' if same else 'NOT the same'} in both programs.\n"
          f"   Strangers that beat the driver, rank correlation with the {len(rho)} agents' functions: median {np.median(rho):.2f}, lowest {min(rho):.2f}")


def without_the_copy():
    import open_agent
    import outside
    import own_vs_stranger as o
    print("3. Yes to impossible pairs by the usual test, with the copy and without it")
    for f in sorted((HERE / "results").glob("stress_data_*real*.csv")) + [HERE / "results" / "network_data.csv"]:
        R = rows(f.name)
        a, b = ("brain", "reactions") if "brain" in R[0] else ("a", "b")
        for target in sorted({r["target"] for r in R}):
            every = [r for r in R if r["target"] == target and r[a][:3] != r[b][:3]]
            less = [r for r in every if "s04" not in (r[a][:3], r[b][:3])]
            with_it, without = (100 * np.mean([r["standard"] == "True" for r in s]) for s in (every, less))
            print(f"   {f.stem:40s} {target:13s} {with_it:5.1f}%  {without:5.1f}%")
    print("   Own signal against strangers' signals (own_vs_stranger.py): drivers whose own signal wins, and p")
    for which in ("data", "data_cbramod", "data_labram", "data_biot"):
        who, R = o.pairs("drivers", which)
        for target, (own, far) in R.items():
            said = []
            for keep in (np.arange(len(who)), np.where(who != "s04")[0]):
                x, y = own[np.ix_(keep, keep)], far[np.ix_(keep, keep)]
                ok = np.isfinite(y)
                use = np.where(ok.sum(0) >= 5)[0]
                p, wins, n = o.group_p(np.array([np.mean((x > y)[ok[:, q], q]) - 0.5 for q in use]), who[keep][use])
                said.append(f"{wins} of {n}, p = {p:.1g}")
            print(f"   {which:40s} {target:13s} {said[0]:20s} {said[1]}")
    D, twins, bad, place = open_agent.load("data"), {COPY, "s05_051120m"}, 0, {}
    names = list(D)
    for k in range(20):                                     # the 40 tables, drawn as in open_agent.py
        rng = np.random.default_rng(k)
        while True:
            b, a, c = rng.choice(names, 3, replace=False)
            i, j = open_agent.match(D[a]["t"], D[b]["t"])
            if len(j) and len(m := open_agent.match(D[c]["t"], D[b]["t"][j])[1]) >= 100:
                break
        bad += {a, b} == twins
        unseen = [names[q] for q in np.random.default_rng([k, 2]).permutation(len(names))
                  if names[q] != a and D[names[q]]["driver"] != D[b]["driver"] and len(open_agent.match(D[names[q]]["t"], D[b]["t"][j][m])[0]) >= 100][:20]
        place[k] = [unseen.index(n) for n in sorted(twins & set(unseen)) if b in twins or twins <= {a, *unseen}][:1]
    print(f"   Tables for the agents in which the stranger is the driver's own copy: {bad} of 20")
    changed = looked = 0
    for r in agents():
        ran = r["outside_ran"]
        if place[r["seed"] // 2] and isinstance(ran, list) and isinstance(ran[0], bool):
            far = [x for q, x in enumerate(ran[1:]) if isinstance(x, bool) and q not in place[r["seed"] // 2]]
            looked += 1
            changed += (r["outside"] == "yes") != (ran[0] and outside.stands(sum(far), len(far)))
    print(f"   Verdicts of the outside check (first version) that change without the copy: {changed} of the {looked} that saw it")


def agents(name="open_agent"):
    for model in ("3.1", "3.5"):
        with open(HERE / "results" / f"{name}_gemini-{model}-flash-lite.jsonl") as f:
            yield from map(json.loads, f)


def totals():
    pairs = ridge = 0
    for f in (HERE / "results").glob("*.csv"):
        if re.fullmatch(r"(stress_data|stress_confirm|mouse|wristband)_.*(real|clock|noise)", f.stem):
            n = sum(r["a"].split("_")[0 if "stress" in f.stem else slice(None)] != r["b"].split("_")[0 if "stress" in f.stem else slice(None)] for r in rows(f.name))
            pairs, ridge = pairs + n, ridge + n * ("ridge" in f.stem)
    weeks = sum(r["a"] != r["b"] for f in (HERE / "results").glob("checks_weeks_*.csv") for r in rows(f.name))
    print(f"4. Impossible pairs: {pairs:,} with people and mice (all models, time only, random numbers) + {weeks:,} with everyday tables = {pairs + weeks:,}\n"
          f"   Fitted models: {ridge:,} ridge tests x 600 versions of the outcome x 5 folds = {ridge * 3000:,}")
    free = [x for name in ("open_agent", "open_agent_new_outside_ranked") for r in agents(name) for x in r["runs"].values()]
    fixed = rows("brain_agent_90_s_average_gemini-3.5-flash-lite.csv")
    tokens = sum(x[0] + x[1] for x in free) + sum(int(float(r["tokens_in"])) + int(float(r["tokens_out"])) for r in fixed)
    print(f"   Runs of Gemini agents: {len(free)} that write their own code + {len(fixed)} with fixed tools = {len(free) + len(fixed)}, {tokens:,} tokens")


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        yes = list(pool.map(made_up, range(200), chunksize=5))
    print(f"1. 200 made-up tables, drift only: the check supported {sum(s for s, _ in yes)}. "
          f"The usual test said yes to {100 * np.mean([a for _, a in yes]):.0f}% of the impossible pairs.")
    second_program()
    without_the_copy()
    totals()

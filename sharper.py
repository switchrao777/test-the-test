"""The outside check, third version: each reaction instead of a 90-second average.

    python sharper.py old      # development: the 40 tables the agents were given
    python sharper.py new      # the test, run once: 35 recordings that no agent had seen
    python sharper.py fresh    # the same recordings with functions that agents wrote for them (rule 12)

With one driver, the second version (ranked.py) keeps few true links: 14 of 40 on the old tables, 18% on the new recordings. The
averaging is to blame. Its tables hold the reaction time averaged over the last 90 seconds, a common label for drowsiness. That
average moves slowly, so anything that drifts seems to follow it, strangers' brains included, and it hides what the brain does just
before each reaction. The third version asks about each single reaction.

On the old tables it keeps 34 of 40 true links with one driver and lets none of 40 false claims through. On all functions and old
recordings it keeps 76% with one driver, 78% with two and 99% with five. With plain R2 and every stranger in the driver's place
once, 2.0% of 650 false claims get through, and 1.2% of 520 when the reactions are made up and only drift.

Rules, written down on 25 Dec 2026 after that, and before anything here was run on the new recordings:
  1. Same claim, same functions and same recordings as in ranked.py: the 80 scores that the two Gemini models handed in for the old
     tables (results/handed_in_functions.json), and the 35 later recordings of 19 drivers. A function never judges the person it was
     written for.
  2. The outcome is each single reaction, as its place among the driver's reactions (0 fastest, 1 slowest), because a few reactions
     take ten times as long as the others.
  3. The strangers are all recordings of other people with at least 100 events at the same time of the drive, 56 to 59 of them
     instead of 20. The claim stands if at most 5% of the places are as good, so the driver's own brain may lose to one or two of
     them. Each comparison uses the same rows for both. Ties and failed scores count for the stranger.
  4. Several drivers: the claim stands if places drawn at random would add up to so little at most 5% of the time.
  5. Main result: one driver, true links kept and false claims, next to the first and the second version on the same recordings with
     the same functions. For false claims a stranger's brain, picked at random for each recording, takes the place of the driver's
     own. Also reported: 2, 3 and 5 drivers. Ranges are 95% intervals from resampling people.
  6. Some drivers hardly ever slow down, so there is little to predict. Also reported: one driver, only recordings where the slowest
     tenth of the reactions takes at least 1.5 times the median. This looks at the reactions alone, so it cannot favour a brain.
  7. Predictions: with one driver the third version keeps about 60% of the true links (the second kept 18%), and about 70% where the
     reactions vary. With five drivers it keeps at least 90%. That is less than on the old recordings, because the second version also
     lost a third on the way to the new ones. False claims are 5% or less for any number of drivers.
  8. It counts as better than the second version if it keeps more true links with one driver, with a range that stays above zero, and
     the range of its false claims does not lie above 5%.
  9. It is run once, and reported whatever comes out.
 10. The recordings are not untouched. They gave the false alarm rates of the usual tests and the group test on 24 Dec
     (own_vs_stranger.py: the own signal wins for 17 of 19 people, single reactions), and the test of the second version this
     morning. Nothing in this check was tuned on them.
 11. The public data has one recording twice, as s04_051130m and as s05_051120m. Here it counts once.
 12. Added on 25 Dec in the evening, when the results of rule 9 in ranked.py were in (the first two versions with functions that agents
     wrote for the new recordings), and before anything here was run with those functions: fresh. The same check and the same recordings
     with those 140 scores, as the agents wrote them (ranked.mend). One driver is the recording that a function was written for, with
     the brain that the agent saw: the driver's own or the stranger's. Several drivers are other people's recordings, as in rule 5.
     Prediction: with one driver it keeps about half of the true links, with five at least 90%, and false claims are 5% or less for any
     number of drivers. It is run once, and reported whatever comes out.
"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache, reduce
from pathlib import Path

import numpy as np

import outside

HERE = Path(__file__).resolve().parent
COPY, TWIN = "s04_051130m", "s05"     # the public data has one recording twice, as s04_051130m and as s05_051120m
LEAST, LEVEL, VARIES, SIZES, SECONDS = 100, 0.05, 1.5, (2, 3, 5), 900
FIELDS = ("model", "table", "truth", "seen", "person", "recording", "varies", "place_own", "strangers_own", "place_stranger", "strangers_stranger", "problem")


def recordings(which):
    """({name: recording}, [(driver's recording, the stranger that stands in for the driver)])"""
    import open_agent as o
    D = o.load("data")
    D[COPY]["driver"] = TWIN
    if which == "old":                                           # the drivers and strangers of the agents' own tables
        names, cases = list(D), []
        for k in range(20):
            rng = np.random.default_rng(k)
            while True:
                b, a, c = rng.choice(names, 3, replace=False)
                i, j = o.match(D[a]["t"], D[b]["t"])
                if len(j) and len(o.match(D[c]["t"], D[b]["t"][j])[0]) >= LEAST:
                    break
            cases.append((b, a))
        return D, cases
    new = o.load("confirm")
    D |= new
    if which == "fresh":                                         # the strangers that the agents saw
        return D, [o.make(2 * k, new, each=True)[0]["pair"] for k in range(len(new))]
    cases = []
    for k, b in enumerate(new):
        far = [a for a in D if D[a]["driver"] != D[b]["driver"] and a != COPY and len(o.match(D[a]["t"], D[b]["t"])[0]) >= LEAST]
        cases.append((b, np.random.default_rng([k, 3]).choice(far)))
    return D, cases


def tables(D, b, own):
    """Two lists of tables on the same rows: the brain in question, and every stranger's brain."""
    from open_agent import match, table
    F = lambda d, i: d["regions"][i].reshape(len(i), 5, 4).mean(1)
    B, O = D[b], D[own]
    y = (B["rt"].argsort().argsort() + 0.5) / len(B["rt"])       # each reaction as its place among the driver's reactions, 0 fastest, 1 slowest
    i, j = (np.arange(len(y)),) * 2 if own == b else match(O["t"], B["t"])
    one, other = [], []
    for s, S in D.items():
        if S["driver"] in (B["driver"], O["driver"]) or s == COPY:
            continue
        k, m = match(S["t"], B["t"][j])
        if len(k) >= LEAST:
            one.append(table(B["t"][j[m]], F(O, i[m]), y[j[m]]))
            other.append(table(B["t"][j[m]], F(S, k), y[j[m]]))
    return one, other


def judge(code, case):
    """(place, number of strangers) for the driver's own brain and for the stranger that stands in, for one recording."""
    every = [t for one, other in case for t in (*one, *other)]
    once = list(dict.fromkeys(every))                                # strangers who drove longer leave the driver's own table as it is
    said = outside.run(code, once, seconds=SECONDS, name="score")
    if isinstance(said, list):
        score = dict(zip(once, said))
        said = [score[t] for t in every]
    out, at = [], 0
    for one, _ in case:
        n = len(one)
        out.append((outside.place(said[at:at + n], said[at + n:at + 2 * n]) if isinstance(said, list) else n + 1, n))      # no answer in time is a no
        at += 2 * n
    return *out[0], *out[1], "" if isinstance(said, list) else said


def run(which, workers=8):
    """Every function on every recording. Finished rows are kept, so it can be stopped and carried on."""
    D, cases = recordings(which)
    P = [(tables(D, b, b), tables(D, b, a)) for b, a in cases]
    varies = [np.quantile(D[b]["rt"], 0.9) / np.median(D[b]["rt"]) for b, _ in cases]
    F = json.load(open(HERE / "results" / "handed_in_functions.json"))
    if which == "fresh":
        import ranked
        F = ranked.functions(which, [{"person": D[b]["driver"]} for b, _ in cases])
    f = HERE / "results" / f"sharper_{which}.csv"
    done = {(r["model"], r["table"], r["recording"]) for r in csv.DictReader(open(f))} if f.exists() else set()
    left = [(k, i) for k in range(len(P)) for i in range(len(F)) if (F[i]["model"], str(F[i]["table"]), str(k)) not in done]
    left.sort(key=lambda j: which == "fresh" and F[j[1]]["table"] // 2 != j[0])               # first the recording that a function was written for
    with open(f, "a", newline="") as out, ThreadPoolExecutor(workers) as ex:
        w = csv.writer(out)
        if not done:
            w.writerow(FIELDS)
        jobs = {ex.submit(judge, F[i]["score"], P[k]): (k, i) for k, i in left}
        for job in as_completed(jobs):
            k, i = jobs[job]
            w.writerow((F[i]["model"], F[i]["table"], F[i]["truth"], F[i]["person"], D[cases[k][0]]["driver"], k, f"{varies[k]:.2f}", *job.result()))
            out.flush()


@lru_cache(None)
def highest(strangers):
    """The highest sum of places that is still a yes, for drivers with these numbers of strangers."""
    p = np.cumsum(reduce(np.convolve, [np.full(n + 1, 1 / (n + 1)) for n in strangers]))
    return int((p <= LEVEL + 1e-9).sum()) + len(strangers) - 1


def one_driver(rows, pool):
    """Percent of recordings with a yes: first, second and third version on own brains, the same on strangers', and the gain over the second.
    Every person counts the same, and so does every function. A function never judges the person it was written for."""
    got = []
    for (_, _, seen), Q in rows.items():
        got.append(np.mean([np.mean([r["yes"] for r in Q[p]], 0) for p in pool if p != seen and p in Q], 0))
    m = 100 * np.mean(got, 0)
    return np.append(m, m[2] - m[1])


def own_table(every):
    """The same seven numbers as in one_driver(), for each function on the recording it was written for (rule 12)."""
    q = {}
    for r in every:
        if int(r["table"]) // 2 == int(r["recording"]):
            far = r["truth"] == "stranger"
            q.setdefault(r["person"], np.zeros((2, 4)))[int(far)] += *r["yes"][3 * far:3 * far + 3], 1

    def share(pool):
        a, b = sum(q[p] for p in pool)
        return 100 * np.array([*a[:3] / a[3], *b[:3] / b[3], (a[2] - a[1]) / a[3]])
    names, rng = sorted(q), np.random.default_rng(0)
    return share(names), *np.percentile([share([names[i] for i in rng.integers(len(names), size=len(names))]) for _ in range(2000)], [2.5, 97.5], axis=0)


def several(rows, k, pool, draws, rng):
    """Random cases of k people from the pool, one recording each. Percent of cases with a yes: own brains, and strangers in their place."""
    got = np.zeros(2)
    for (_, _, seen), Q in rows.items():
        others = [Q[p] for p in pool if p != seen and p in Q]                    # someone drawn twice by the resampling counts as two people
        for _ in range(draws):
            case = [others[w][rng.integers(len(others[w]))] for w in rng.permutation(len(others))[:k]]
            got += [sum(r[c][0] for r in case) <= highest(tuple(sorted(r[c][1] for r in case))) for c in ("own", "stranger")]
    return 100 * got / draws / len(rows)


def read(which):
    """{function: {person: [what it says about each of their recordings]}}"""
    key = lambda r: (r["model"], r["table"], r["recording"])
    before = {key(r): r for r in csv.DictReader(open(HERE / "results" / f"ranked_{which}.csv"))}
    rows = {}
    for r in csv.DictReader(open(HERE / "results" / f"sharper_{which}.csv")):
        b, side = before[key(r)], {c: (int(r[f"place_{c}"]), int(r[f"strangers_{c}"])) for c in ("own", "stranger")}
        few = outside.stands(int(b["yes_unseen"]), 20)
        r |= side | {"yes": [f(c) for c in ("own", "stranger") for f in (
            lambda c: int(b[f"yes_{c}"]) and few, lambda c: b[f"place_{c}"] == "1", lambda c: side[c][0] <= highest((side[c][1],)))]}
        rows.setdefault((r["model"], r["table"], r["seen"]), {}).setdefault(r["person"], []).append(r)
    return rows


def summary(which):
    rows = read(which)
    every = [r for Q in rows.values() for q in Q.values() for r in q]
    print(f"  {len(rows)} functions, {len({r['recording'] for r in every})} recordings of {len({r['person'] for r in every})} people")
    if which != "new":
        for truth, side, at in (("own brain", "own", 0), ("stranger", "stranger", 3)):
            t = [r["yes"] for r in every if int(r["table"]) // 2 == int(r["recording"]) and r["truth"] == truth]
            print(f"  each function on the driver it was written for, {truth:9s}: yes in {' / '.join(str(sum(y[at + v] for y in t)) for v in range(3))} of {len(t)} (first / second / third version)")
    print("  Percent of cases with a yes, and 95% ranges from resampling people")
    if which == "fresh":
        m, lo, hi = own_table(every)
        cell = lambda i: f"{m[i]:3.0f}% ({lo[i]:.0f}-{hi[i]:.0f})"
        print("  each function on the recording it was written for")
        for v, version in enumerate(("first", "second", "third")):
            print(f"    one driver, {version:6s} version: true links kept {cell(v)}, false claims {cell(3 + v)}")
        print(f"    gain of the third over the second: {m[6]:+.0f} ({lo[6]:+.0f} to {hi[6]:+.0f})", flush=True)
    for name, keep in (("all recordings", 0), (f"slowest tenth of the reactions at least {VARIES} x the median", VARIES)):
        part = {f: {p: q for p, q in ((p, [r for r in q if float(r["varies"]) >= keep]) for p, q in Q.items()) if q} for f, Q in rows.items()}
        people = sorted({p for Q in part.values() for p in Q})
        rng, m = np.random.default_rng(1), one_driver(part, people)
        lo, hi = np.percentile([one_driver(part, [people[i] for i in rng.integers(len(people), size=len(people))]) for _ in range(500)], [2.5, 97.5], axis=0)
        cell = lambda i: f"{m[i]:3.0f}% ({lo[i]:.0f}-{hi[i]:.0f})"
        print(f"  {name}: {len({r['recording'] for Q in part.values() for q in Q.values() for r in q})} recordings of {len(people)} people")
        for v, version in enumerate(("first", "second", "third")):
            print(f"    one driver, {version:6s} version: true links kept {cell(v)}, false claims {cell(3 + v)}")
        print(f"    gain of the third over the second: {m[6]:+.0f} ({lo[6]:+.0f} to {hi[6]:+.0f})", flush=True)
        for k in SIZES if not keep else ():
            rng = np.random.default_rng(k)
            m = several(rows, k, people, 200, rng)
            b = np.percentile([several(rows, k, [people[i] for i in rng.integers(len(people), size=len(people))], 4, rng) for _ in range(200)], [2.5, 97.5], axis=0)
            print(f"    {k} drivers, third version: true links kept {m[0]:3.0f}% ({b[0][0]:.0f}-{b[1][0]:.0f}), false claims {m[1]:3.0f}% ({b[0][1]:.0f}-{b[1][1]:.0f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("old", "new", "fresh"))
    ap.add_argument("--read", action="store_true", help="only print the summary of the saved results")
    a = ap.parse_args()
    if not a.read:
        run(a.what)
    summary(a.what)

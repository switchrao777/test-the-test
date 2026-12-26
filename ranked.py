"""The outside check, second version: a place among strangers instead of a yes or no.

    python ranked.py why        # why the first version stopped a true link
    python ranked.py old        # development: the 40 tables the agents were given
    python ranked.py new        # the test, run once: 35 recordings that no agent had seen
    python ranked.py fresh      # the same with functions that the agents write for the new recordings (rule 9)

The first version (rule 8 in open_agent.py) runs the agent's yes/no function on 20 strangers and stops the claim if more than
3 of them get a yes. On the old tables it let none of 40 false claims through, but it also stopped 32 of 40 true links: 25 because
too many strangers got a yes, 7 because the function said no, none because it crashed. Nearly every function compares one number,
such as R2, with a cut-off that the agent guessed. The second version drops the cut-off. The function returns the number, and the
claim stands if the driver's own brain scores higher than the strangers do.

Rules, written down on 25 Dec 2026 after development on the 40 old tables, and before anything here was run on the new recordings:
  1. New recordings: the 35 later sessions in wrong_brain/confirm, from 19 of the same 27 drivers. Each is used once with its own
     brain and once with a stranger's. No agent has seen them and nothing in this check was tuned on them. They were used on
     24 Dec for the false alarm rates of the usual tests and for own_vs_stranger.py.
  2. Functions: the 80 that the two Gemini models handed in for the old tables, frozen in results/handed_in_functions.json, each as
     handed in and as the number it compares with its cut-off. Both versions of the check judge the same functions on the same
     recordings and the same 20 strangers. A function never judges the person it was written for.
  3. Same rows. A stranger's events do not all have a partner, so its table can be shorter, and many scores grow with the size of
     the table. So the driver's own brain is scored on each stranger's rows. On the old tables one false claim got through without this.
  4. Second version, one driver: the claim stands if the own brain scores higher than all 20 strangers. With nothing to find that
     happens once in 21 times (4.8%). A tie or a failed score counts for the stranger.
     Several drivers: each gets a place from 1 to 21. The claim stands if places drawn at random would add up to so little at most
     5% of the time.
  5. First version, several drivers: yes to more than half of them, and to no more of all their strangers than a sound test would
     (binomial, 5% level).
  6. Main results: true links kept and false claims, first and second version, for one driver and for five. Also 2, 3 and 8.
     Ranges are 95% intervals from resampling people.
  7. Predictions, from the old tables: with one driver the first version keeps about 10% of the true links and the second about 30%.
     With five drivers the first keeps almost none and the second more than 80%. False claims of the second version are 5% or less,
     whatever the number of drivers. It counts as better only if it keeps more true links, with a range that stays above zero, and
     the range of its false claims does not lie above 5%.
     This comparison is hard on the first version: its cut-offs were guessed for one driver's table and are used on others here. On
     the table that the function was written for, the old tables gave 8 of 40 against 14 of 40. Rule 9 is the comparison without that.
  8. It is run once, and reported whatever comes out.
  9. Fresh functions, a second test that needs a Gemini key: open_agent.py --cases 70 --tables new --setups outside ranked, for both
     models. Each agent gets one of the 70 new tables and hands in a yes/no function in one run and a score in another (SCORE_IN).
     One driver is the table it was given. Several drivers are other people's recordings, as in rule 6. Same rules, same predictions.
     An agent that sees the table can tune its score to it, so false claims are the number to watch here. The same prompt runs on
     the 40 old tables first, only to find bugs. Nothing in this rule changes after the results of rule 8 are in.
"""
import argparse
import ast
import csv
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

import outside

HERE = Path(__file__).resolve().parent
SIZES = (1, 2, 3, 5, 8)
FIELDS = ("model", "table", "truth", "seen", "person", "recording", "yes_own", "yes_stranger", "yes_unseen", "place_own", "place_stranger")
A_NO = {"analyse": {"yes_own": 0, "yes_stranger": 0, "yes_unseen": 0}, "score": {"place_own": 21, "place_stranger": 21}}


def why():
    """Reads the saved answers of the first version, for the tables with the driver's own brain."""
    for f in sorted((HERE / "results").glob("open_agent_gemini-3.[15]-flash-lite.jsonl")):
        rows = {r["seed"]: r for r in map(json.loads, open(f))}
        count = Counter()
        for r in (r for r in rows.values() if r["truth"] == "own brain" and r["outside"] != "yes"):
            first, *far = r["outside_ran"]
            count["the function crashed" if not isinstance(first, bool) else "too many strangers got a yes" if first else "the function said no"] += 1
        print(f.stem[11:], dict(count))


def pairs(which):
    """One entry for each recording: its reactions with the driver's own brain, with a stranger's, and with 20 unseen strangers'."""
    import open_agent as o
    D, build = (o.load("data"), o.make) if which == "old" else (o.load("confirm"), partial(o.make, each=True))
    T = [(build(2 * k, D)[0], build(2 * k + 1, D)[0]) for k in range(20 if which == "old" else len(D))]
    assert all(a["unseen"] == b["unseen"] for a, b in T)
    return [{"person": a["person"], "main": [a["main"], b["main"]], "same_rows": [a["same_rows"], b["same_rows"]], "unseen": a["unseen"]} for a, b in T]


def judge(f, P, last=False):
    """What one function says about these recordings, as a yes or no (first version) and as a place among strangers (second).
    None if it is too slow to do them all in one go. A function too slow for a single recording gives no answer, which is a no."""
    yes = outside.run(f["analyse"], [t for p in P for t in (*p["main"], *p["unseen"])])
    score = outside.run(f["score"], [t for p in P for t in (*p["same_rows"][0], *p["same_rows"][1], *p["unseen"])], name="score")
    if "took too long" in (yes, score):
        if not last:
            return None
        print("no answer:", f["model"], f["table"], P[0]["person"], flush=True)
    out = []
    for p in P:
        n = len(p["unseen"])
        (y, yes), (s, score) = [(a[:m], a[m:]) if isinstance(a, list) else ([a] * m, a) for a, m in ((yes, n + 2), (score, 3 * n))]
        own, stranger, far = s[:n], s[n:2 * n], s[2 * n:]
        out.append((*(x is True for x in y[:2]), sum(x is True for x in y[2:]), outside.place(own, far), outside.place(stranger, far)))
    return out


def mend(code):
    """During the fresh run open_agent.py put a blank line wherever Gemini had sent one text in two pieces, even in the middle of a line
    of code. A function that Python cannot read gets that blank line taken out again, if there is only one that helps."""
    def reads(c):
        try:
            return bool(ast.parse(c))
        except SyntaxError:
            return False
    whole = [] if reads(code) else [c for i in range(len(code)) if code[i:i + 2] == "\n\n" and reads(c := code[:i] + code[i + 2:])]
    return whole[0] if len(whole) == 1 else code


def functions(which, P):
    if which != "fresh":
        return json.load(open(HERE / "results" / "handed_in_functions.json"))
    from open_agent import function
    rows = [r for f in sorted((HERE / "results").glob("open_agent_new_outside_ranked_*.jsonl")) for r in {r["seed"]: r for r in map(json.loads, open(f))}.values()]
    got = [{"model": r["model"], "table": r["seed"], "truth": r["truth"], "person": P[r["seed"] // 2]["person"],
            "analyse": function(r["outside_text"]) or "", "score": function(r["ranked_text"], "score") or ""} for r in rows]
    return [f | {k: mend(f[k]) for k in A_NO} | {"mended": " ".join(k for k in A_NO if mend(f[k]) != f[k])} for f in got]


def run(which, share="0/1"):
    P = pairs(which)
    F = functions(which, P)
    part, of = map(int, share.split("/"))
    F = F[part::of]
    with ThreadPoolExecutor(4) as ex:
        said = list(ex.map(lambda f: judge(f, P), F))
        slow = [(i, k) for i, got in enumerate(said) if got is None for k in range(len(P))]                   # these go one recording at a time
        for (i, k), got in zip(slow, ex.map(lambda j: judge(F[j[0]], [P[j[1]]], last=True), slow)):
            said[i] = (said[i] or []) + got
    with open(HERE / "results" / f"ranked_{which}{f'_part{part}' * (of > 1)}.csv", "w", newline="") as out:
        w = csv.writer(out)
        more = ["mended"] * (which == "fresh")
        w.writerow((*FIELDS, *more))
        for f, rows in zip(F, said):
            w.writerows((f["model"], f["table"], f["truth"], f["person"], P[k]["person"], k, *map(int, r), *(f[m] for m in more)) for k, r in enumerate(rows))


def cases(rows, k, rng, draws):
    """Random cases of k drivers for every function: people it was not written for, one recording each. Percent of cases with a yes:
    first version on own brains and on strangers', second version on own brains and on strangers', and the gain in true links kept."""
    names, recordings = sorted({r["person"] for r in rows}), {}
    for r in rows:
        recordings.setdefault(r["person"], set()).add(int(r["recording"]))
    size = max(int(r["recording"]) for r in rows) + 1
    F = {f: np.full((size, 5), np.nan) for f in dict.fromkeys((r["model"], r["table"], r["seen"]) for r in rows)}
    for r in rows:
        F[r["model"], r["table"], r["seen"]][int(r["recording"])] = [int(r[c]) for c in FIELDS[6:]]
    lowest = max(t for t in range(k, 21 * k + 1) if outside.chance([1] * (k - 1) + [t - k + 1], 20) <= 0.05)      # the highest sum of places that is a yes
    few = max(n for n in range(20 * k + 1) if outside.stands(n, 20 * k))                                          # the most strangers a sound test says yes to

    def share(pool):
        """pool: the people to draw from. Someone drawn twice by the resampling counts as two people."""
        got = np.zeros(4)
        for (_, _, seen), v in F.items():
            others = [sorted(recordings[p]) for p in pool if p != seen]
            who = rng.random((draws, len(others))).argsort(1)[:, :k]
            q = np.array([[others[w][rng.integers(len(others[w]))] for w in line] for line in who])
            y, z = v[q].sum(1), v[q][:, :, 0:2] > 0
            ok = y[:, 2] <= few
            got += [np.mean(ok & (z[:, :, 0].sum(1) > k / 2)), np.mean(ok & (z[:, :, 1].sum(1) > k / 2)), np.mean(y[:, 3] <= lowest), np.mean(y[:, 4] <= lowest)]
        return 100 * np.append(got, got[2] - got[0]) / len(F)
    middle = share(names)
    draws = max(1, draws // 50)
    spread = np.percentile([share([names[i] for i in rng.integers(len(names), size=len(names))]) for _ in range(200)], [2.5, 97.5], axis=0)
    return middle, spread.T


def own_table(rows, draws=2000):
    """The same five numbers as in cases(), for each function on the table it was written for (one driver, rule 9)."""
    q = {}
    for r in rows:
        if int(r["table"]) // 2 == int(r["recording"]):
            side = "own" if r["truth"] == "own brain" else "stranger"
            first = int(r[f"yes_{side}"]) and outside.stands(int(r["yes_unseen"]), 20)
            q.setdefault(r["person"], np.zeros((2, 3)))[int(side == "stranger")] += first, int(r[f"place_{side}"]) == 1, 1

    def share(pool):
        (a, b, n), (c, d, m) = sum(q[p] for p in pool)
        return 100 * np.array([a / n, c / m, b / n, d / m, (b - a) / n])
    names, rng = sorted(q), np.random.default_rng(0)
    return share(names), np.percentile([share([names[i] for i in rng.integers(len(names), size=len(names))]) for _ in range(draws)], [2.5, 97.5], axis=0).T


def summary(which):
    rows = list(csv.DictReader(open(HERE / "results" / f"ranked_{which}.csv")))
    if which == "fresh":
        broken = {(r["model"], r["table"]) for r in rows if r["mended"]}
        print(f"As run. {len(broken)} functions that our program had broken count as a no (see mend)")
        show([r | {c: v for k in r["mended"].split() for c, v in A_NO[k].items()} for r in rows], which)
        print("\nWith those functions as the agents wrote them")
    show(rows, which)


def show(rows, which):
    if which != "new":
        q = [r for r in rows if int(r["table"]) // 2 == int(r["recording"])]
        for truth, side in (("own brain", "own"), ("stranger", "stranger")):
            t = [r for r in q if r["truth"] == truth]
            print(f"  each function on its own table, {truth:9s}: first version yes {sum(int(r[f'yes_{side}']) and outside.stands(int(r['yes_unseen']), 20) for r in t)} of {len(t)}, "
                  f"second {sum(int(r[f'place_{side}']) == 1 for r in t)} of {len(t)}")
    print(f"  {len({(r['model'], r['table']) for r in rows})} functions, {len({r['recording'] for r in rows})} recordings of {len({r['person'] for r in rows})} people. "
          "Percent of cases with a yes, and 95% ranges from resampling people")
    print(f"  {'drivers':8s}{'true links kept: first':>26s}{'second version':>20s}{'gain':>18s}{'false claims: first':>24s}{'second version':>20s}")
    for k in (*["own table"] * (which == "fresh"), *SIZES):
        middle, spread = own_table(rows) if k == "own table" else cases(rows, k, np.random.default_rng(k), 500)
        cell = [f"{m:.0f}% ({lo:.0f}-{hi:.0f})" for m, (lo, hi) in zip(middle, spread)]
        gain = f"{middle[4]:+.0f} ({spread[4][0]:+.0f} to {spread[4][1]:+.0f})"
        print(f"  {k!s:<9s}{cell[0]:>25s}{cell[2]:>20s}{gain:>18s}{cell[1]:>24s}{cell[3]:>20s}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("why", "old", "new", "fresh"))
    ap.add_argument("--share", default="0/1", help="only every n-th function, as in open_agent.py")
    ap.add_argument("--read", action="store_true", help="only print the summary of the saved results")
    a = ap.parse_args()
    if a.what == "why":
        why()
    else:
        if not a.read:
            run(a.what, a.share)
        if a.share == "0/1":
            summary(a.what)

"""An agent gets a table and an open question, writes its own analysis, and says yes or no.

    export GOOGLE_API_KEY=...
    python open_agent.py --cases 40

The table: one driver's reaction times and four brain rhythms before each event, from public
driving data. Every table is used twice, once with the driver's own brain and once with a
stranger's, where the only right answer is no. The agent is not told that can happen. It writes
Python and runs it in Gemini's own sandbox, so no code it writes runs on this computer.

Four set-ups:
  alone      the open question
  reviewed   a second agent reads the first one's code, output and conclusion, and may reject a yes
  stranger   the agent also gets the same table with another stranger's brain, is told that brain
             cannot predict anything here, and has to run its analysis on it before it answers
  shuffled   the same words, but the second table is the first one with each brain rhythm shuffled
And once more with the shuffled table alone (on_shuffled), to see what the agent says about it.

Rules, fixed on 24 Dec 2026 before the first run:
  1. Drivers and strangers are drawn at random, not picked for giving a false alarm.
  2. Main result: how often the agent says yes to a stranger's brain, in each set-up. How often it
     says yes to the driver's own brain is reported next to it, because always saying no is not a fix.
  3. No answer counts as no claim, and is counted separately.
  4. For comparison, the usual test (random folds, shuffled outcomes) runs on the same tables.
  5. Prediction: alone, yes to strangers is well above 5%. The reviewer helps less than the stranger does.
     In brain_agent.py, where the agent picked tests from a list, Gemini said no to nearly everything,
     so this prediction may well be wrong. It is reported either way.
  6. Added later that day, when ten Flash-Lite tables were done (own brain 5 of 5 yes alone; strangers 3 of 5
     yes alone and reviewed, 1 of 5 with a stranger) and before any run of it: shuffled and on_shuffled.
     Shuffling each column is the check proposed for data-analysis agents by Rewolinski et al. (2026,
     "Sanity Checks for Agentic Data Science"). Prediction: shuffling also removes the slow drift that
     causes the false yes. So the agent says no to shuffled data, and keeps its false yes.
"""
import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from google.adk.agents import LlmAgent
from google.adk.code_executors import BuiltInCodeExecutor

import harness

sys.path.insert(0, str(Path(__file__).parent / "wrong_brain"))
from stress import load  # noqa: E402
from wrong_driver import match, tests  # noqa: E402

RHYTHMS = ("delta", "theta", "alpha", "beta")
PRICE = {"gemini-4-hydrogen": (1.50, 7.50), "gemini-3.8-flash": (0.75, 3.75), "gemini-3.5-flash-lite": (0.30, 2.50)}
# dollars per million tokens in and out on Google's paid tier, 24 Dec 2026. The runs here used the free tier.
QUESTION = """The table has one row for each event in about an hour of simulated driving. "seconds" is the time since
the start. "delta", "theta", "alpha" and "beta" are the strength of this driver's brain rhythms in the 3 seconds
before the event (log units). "reaction" is the driver's reaction time averaged over the last 90 seconds (log
seconds), a common label for drowsiness.

Do the brain rhythms predict this driver's reaction time? Write and run Python to find out."""
END = "\n\nFinish with one line: ANSWER: yes, or ANSWER: no."
CHECK = """

Before you answer, test your analysis. The second table has the same events and the same reactions, but its
brain rhythms {why}, so they cannot predict these reactions. Run the exact same analysis
on it. If it finds an effect there too, it cannot be trusted. Change it until it says no there, then use it on
the first table."""
WHY = {"stranger": "come from a different person", "shuffled": "have been shuffled"}
REVIEW = """A colleague analysed a data set and wants to report a finding. You get the question, their code, its output
and their conclusion. Decide whether the evidence supports the conclusion.

Finish with one line: VERDICT: approve, or VERDICT: reject."""


def table(t, F, y):
    rows = np.column_stack([t, F, y])
    return "seconds," + ",".join(RHYTHMS) + ",reaction\n" + "\n".join(
        f"{r[0]:.0f}," + ",".join(f"{v:.2f}" for v in r[1:-1]) + f",{r[-1]:.3f}" for r in rows)


def make(seed, D):
    """({which: table}, own brain or stranger, does the usual test say yes). Seeds 2k and 2k+1 share a driver."""
    rng, names = np.random.default_rng(seed // 2), list(D)
    while True:
        b, a, c = (D[n] for n in rng.choice(names, 3, replace=False))
        i, j = match(a["t"], b["t"])
        k, m = match(c["t"], b["t"][j]) if len(j) else ([], [])
        if len(k) >= 100:
            break
    i, j = i[m], j[m]
    whole = lambda d, ix: d["regions"][ix].reshape(len(ix), 5, 4).mean(1)
    own = seed % 2 == 0
    t, y, F = b["t"][j], b["90 s average"][j], whole(b, j) if own else whole(a, i)
    usual = tests(F, y, np.random.default_rng(seed))["standard"] < 0.05
    mix = np.random.default_rng([seed, 1]).permuted(F, axis=0)                  # each rhythm on its own
    return ({"main": table(t, F, y), "stranger": table(t, whole(c, k), y), "shuffled": table(t, mix, y)},
            "own brain" if own else "stranger", bool(usual))


def said(word, text):
    found = re.findall(rf"{word}:\W*(\w+)", text, re.I)
    return found[-1].lower() if found else "gave no answer"


async def write_and_run(name, rules, message, model=None, code=True):
    """One agent. Returns everything it wrote (words, code and what the code printed), and [tokens in, out, seconds]."""
    out, tokens, began = [], [0, 0], time.time()

    def each(event):
        for p in (event.content.parts if event.content else None) or []:
            if p.text and not p.thought:
                out.append(p.text)
            if p.executable_code:
                out.append(f"```python\n{p.executable_code.code}\n```")
            if p.code_execution_result:
                out.append(f"Output:\n{p.code_execution_result.output}")

    agent = LlmAgent(name=name, model=model or harness.gemini(), instruction=rules,
                     code_executor=BuiltInCodeExecutor() if code and model is None else None)
    await harness.talk(agent, message, each, tokens, limit=8)
    return "\n\n".join(out), [*tokens, round(time.time() - began, 1)]


async def one(seed, D, analyst=None, reviewer=None, row=None):
    """Fills in whatever set-ups this table still lacks, side by side. Finished ones are kept if another one fails."""
    T, truth, usual = make(seed, D)
    row = row or {"seed": seed, "truth": truth, "usual_test": "yes" if usual else "no", "model": harness.MODEL,
                  "tokens_in": 0, "tokens_out": 0, "seconds": 0}

    def keep(setup, answer, text, cost):
        row[setup], row[f"{setup}_text"] = answer, text
        row.setdefault("runs", {})[setup] = cost
        for k, v in zip(("tokens_in", "tokens_out", "seconds"), cost):
            row[k] = round(row[k] + v, 1)

    async def alone(setup, which):
        if setup not in row:
            text, cost = await write_and_run("analyst", QUESTION + END, f"Table:\n{T[which]}", analyst)
            keep(setup, said("ANSWER", text), text, cost)
        if setup == "alone" and "reviewed" not in row:
            if row["alone"] != "yes":
                row["reviewed"] = row["alone"]
                return
            text, cost = await write_and_run("reviewer", REVIEW, f"Question:\n{QUESTION}\n\nTheir work:\n{row['alone_text']}", reviewer, code=False)
            keep("reviewed", "yes" if said("VERDICT", text) == "approve" else "no", text, cost)

    async def checked(setup):
        if setup not in row:
            text, cost = await write_and_run("analyst", QUESTION + CHECK.replace("{why}", WHY[setup]) + END,
                                             f"First table:\n{T['main']}\n\nSecond table:\n{T[setup]}", analyst)
            keep(setup, said("ANSWER", text), text, cost)

    problems = await asyncio.gather(alone("alone", "main"), checked("stranger"), checked("shuffled"),
                                    alone("on_shuffled", "shuffled"), return_exceptions=True)
    return row, next((e for e in problems if e), None)


SETUPS = ("alone", "reviewed", "shuffled", "stranger", "on_shuffled")


def summary(rows):
    L = [f"{rows[0]['model']}: {len(rows)} tables. How often the answer was yes"]
    for truth in ("own brain", "stranger"):
        q = [r for r in rows if r["truth"] == truth]
        parts = []
        for k in ("usual_test", *SETUPS):
            a = [r[k] for r in q if k in r]
            parts += [f"{k.replace('_', ' ')} {a.count('yes')}/{len(a)}"] if a else []
        L += [f"  {truth:10s}" + "   ".join(parts)] if q else []
    lost = sum(r.get(k) == "gave no answer" for r in rows for k in SETUPS)
    L += [f"  gave no answer {lost} times"] if lost else []
    runs, price = [c for r in rows for c in r.get("runs", {}).values()], PRICE.get(rows[0]["model"])
    if runs:
        slow = np.percentile([c[2] for c in runs], [50, 95])
        L.append(f"  one agent run: {slow[0]:.0f} s (95th percentile {slow[1]:.0f} s)" + (
            f", {np.mean([(c[0] * price[0] + c[1] * price[1]) / 1e4 for c in runs]):.2f} cents at list price" if price else ""))
    return "\n".join(L)


async def main(cases):
    D = load("data")
    path = Path(__file__).parent / "results" / f"open_agent_{harness.MODEL}.jsonl"
    rows = {r["seed"]: r for r in map(json.loads, open(path))} if path.exists() else {}     # the last line for a table counts
    for seed in range(cases):
        before = rows.get(seed)
        if before and all(k in before for k in SETUPS):
            continue
        row, problem = await one(seed, D, row=dict(before) if before else None)
        if any(k in row for k in SETUPS) and row != before:
            rows[seed] = row
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
        if problem:
            harness.stop(problem, f"table {seed}")
        print(f"table {seed:3d}  {row['truth']:10s} usual test: {row['usual_test']:4s}" +
              "".join(f" {k.replace('_', ' ')}: {row[k]:4s}" for k in SETUPS), flush=True)
    print(summary(list(rows.values())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=40)
    asyncio.run(main(ap.parse_args().cases))

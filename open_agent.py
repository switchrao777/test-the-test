"""An agent gets a table and an open question, writes its own analysis, and says yes or no.

    export GOOGLE_API_KEY=...
    python open_agent.py --cases 40

The table: one driver's reaction times and four brain rhythms before each event, from public
driving data. Every table is used twice, once with the driver's own brain and once with a
stranger's, where the only right answer is no. The agent is not told that can happen. It writes
Python and runs it in Gemini's own sandbox, so no code it writes runs on this computer.

Three set-ups:
  alone      the open question
  reviewed   a second agent reads the first one's code, output and conclusion, and may reject a yes
  stranger   the agent also gets the same table with another stranger's brain, is told that brain
             cannot predict anything here, and has to run its analysis on it before it answers

Rules, fixed on 24 Dec 2026 before the first run:
  1. Drivers and strangers are drawn at random, not picked for giving a false alarm.
  2. Main result: how often the agent says yes to a stranger's brain, in each set-up. How often it
     says yes to the driver's own brain is reported next to it, because always saying no is not a fix.
  3. No answer counts as no claim, and is counted separately.
  4. For comparison, the usual test (random folds, shuffled outcomes) runs on the same tables.
  5. Prediction: alone, yes to strangers is well above 5%. The reviewer helps less than the stranger does.
     In brain_agent.py, where the agent picked tests from a list, Gemini said no to nearly everything,
     so this prediction may well be wrong. It is reported either way.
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
brain rhythms come from a different person, so they cannot predict these reactions. Run the exact same analysis
on it. If it finds an effect there too, it cannot be trusted. Change it until it says no there, then use it on
the first table."""
REVIEW = """A colleague analysed a data set and wants to report a finding. You get the question, their code, its output
and their conclusion. Decide whether the evidence supports the conclusion.

Finish with one line: VERDICT: approve, or VERDICT: reject."""


def table(t, F, y):
    rows = np.column_stack([t, F, y])
    return "seconds," + ",".join(RHYTHMS) + ",reaction\n" + "\n".join(
        f"{r[0]:.0f}," + ",".join(f"{v:.2f}" for v in r[1:-1]) + f",{r[-1]:.3f}" for r in rows)


def make(seed, D):
    """(main table, control table, own brain or stranger, does the usual test say yes). Seeds 2k and 2k+1 share a driver."""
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
    return table(t, F, y), table(t, whole(c, k), y), "own brain" if own else "stranger", bool(usual)


def said(word, text):
    found = re.findall(rf"{word}:\W*(\w+)", text, re.I)
    return found[-1].lower() if found else "gave no answer"


async def write_and_run(name, rules, message, tokens, model=None, code=True):
    """One agent. Returns everything it wrote: words, code and what the code printed."""
    out = []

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
    return "\n\n".join(out)


async def one(seed, D, analyst=None, reviewer=None):
    main, control, truth, usual = make(seed, D)
    tokens, row, began = [0, 0], {"seed": seed, "truth": truth, "usual_test": "yes" if usual else "no"}, time.time()
    text = await write_and_run("analyst", QUESTION + END, f"Table:\n{main}", tokens, analyst)
    row["alone"], row["alone_text"] = said("ANSWER", text), text
    row["reviewed"] = row["alone"]
    if row["alone"] == "yes":
        view = await write_and_run("reviewer", REVIEW, f"Question:\n{QUESTION}\n\nTheir work:\n{text}", tokens, reviewer, code=False)
        row["reviewed"], row["review_text"] = "yes" if said("VERDICT", view) == "approve" else "no", view
    text = await write_and_run("analyst", QUESTION + CHECK + END, f"First table:\n{main}\n\nSecond table:\n{control}", tokens, analyst)
    row["stranger"], row["stranger_text"] = said("ANSWER", text), text
    return row | {"model": harness.MODEL, "tokens_in": tokens[0], "tokens_out": tokens[1],
                  "seconds": round(time.time() - began, 1)}


def summary(rows):
    L = [f"{rows[0]['model']}: {len(rows)} tables. How often the answer was yes"]
    for truth in ("own brain", "stranger"):
        q = [r for r in rows if r["truth"] == truth]
        if q:
            L.append(f"  {truth:10s}" + "   ".join(f"{k.replace('_', ' ')} {sum(r[k] == 'yes' for r in q)}/{len(q)}"
                                                    for k in ("usual_test", "alone", "reviewed", "stranger")))
    lost = sum(r[k] == "gave no answer" for r in rows for k in ("alone", "stranger"))
    L += [f"  gave no answer {lost} times"] if lost else []
    slow, cost = np.percentile([r["seconds"] for r in rows], [50, 95]), PRICE.get(rows[0]["model"])
    L.append(f"  per table: {slow[0]:.0f} s (95th percentile {slow[1]:.0f} s)" + (
        f", {np.mean([(r['tokens_in'] * cost[0] + r['tokens_out'] * cost[1]) / 1e4 for r in rows]):.2f} cents at list price" if cost else ""))
    return "\n".join(L)


async def main(cases):
    D = load("data")
    path = Path(__file__).parent / "results" / f"open_agent_{harness.MODEL}.jsonl"
    rows = [json.loads(s) for s in open(path)] if path.exists() else []
    seen = {r["seed"] for r in rows}
    for seed in range(cases):
        if seed in seen:
            continue
        try:
            row = await one(seed, D)
        except Exception as e:
            harness.stop(e, f"table {seed}")
        rows.append(row)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"table {seed:3d}  {row['truth']:10s} usual test: {row['usual_test']:4s} alone: {row['alone']:4s} "
              f"reviewed: {row['reviewed']:4s} with a stranger: {row['stranger']}", flush=True)
    print(summary(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=40)
    asyncio.run(main(ap.parse_args().cases))

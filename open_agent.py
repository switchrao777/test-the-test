"""An agent gets a table and an open question, writes its own analysis, and says yes or no.

    export GOOGLE_API_KEY=...
    python open_agent.py --cases 40
    python open_agent.py --cases 40 --tables weeks       # rule 7: everyday tables instead of brains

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
  outside    the agent hands in its analysis as a function. We run it on strangers that the agent never sees
  ranked     the function returns a score, and this table has to score higher than those strangers (--setups ranked)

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
  7. Added at 21:20 that day, before any run of it: --tables weeks. The same set-ups on the everyday tables of
     wrong_weeks/ that fit in a prompt (at most six signals: bikes, air, traffic, power, in turn). The stranger
     is the same place in other weeks. Prediction: the same pattern as with brains. The agent can see the hour,
     so one that takes the daily rhythm into account answers these correctly.
  8. Added at 21:30 that day, after reading how the agent dealt with the check on the first 16 driver tables, and
     before any run of this: outside. When the agent runs the check itself, it sometimes looks for an analysis that
     says yes to the first table and no to the second (tables 5, 7, 12, 15), or shuffles the second table itself so
     that it says no (13).
     Our own words, "change it until it says no there", invite some of that. So here the check is not in its hands.
     It hands in a function and is told that this will be run on signals of others that it cannot see. We run it on
     the first table and on up to 20 strangers. A yes stands if the function says yes to the first table, and to no
     more strangers than a sound test would (binomial, 5% level: at most 3 of 20). No function that works is no
     claim. Prediction: fewer false claims than in any set-up where the agent checks itself, and fewer true ones too,
     because an unsound analysis is stopped even when its answer happens to be right.
  9. Added at 23:35 that day, before any run of it: a fourth model, Gemini 3.1 Flash-Lite, on the same 40 tables. The day's
     free requests for 3.5 Flash-Lite ran out at table 32. That run is finished the next day. Both are reported in full.
 10. Added on 25 Dec, before any run of it: ranked. The check in rule 8 let no false claim through, but stopped 32 of 40 true ones.
     Here the agent hands in a score instead of a yes or no, and the claim stands if this table scores higher than all 20 strangers
     on the same rows. --tables new are 35 recordings that no agent had seen, each used with its own brain and with a stranger's.
     The rules of that test are in ranked.py.
"""
import argparse
import asyncio
import json
import re
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
from google.adk.agents import LlmAgent
from google.adk.code_executors import BuiltInCodeExecutor

import harness
import outside

sys.path.insert(0, str(Path(__file__).parent / "wrong_brain"))
from own_vs_stranger import people  # noqa: E402
from stress import load  # noqa: E402
from wrong_driver import match, tests  # noqa: E402

RHYTHMS = ("delta", "theta", "alpha", "beta")
PRICE = {"gemini-4-hydrogen": (1.50, 7.50), "gemini-3.8-flash": (0.75, 3.75), "gemini-3.5-flash-lite": (0.30, 2.50), "gemini-3.1-flash-lite": (0.25, 1.50)}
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
HAND_IN = """

When you are done, hand in your analysis as one Python function, analyse(df). It gets a table with the same columns
as a pandas DataFrame, and returns True if the brain rhythms predict the reactions there and False if not. Write it
out in full in one code block at the end, with its imports. We will run it on this table, and on tables with brain
rhythms from other people, where the right answer is False. You cannot see those."""
SCORE_IN = """

When you are done, hand in your analysis as one Python function, score(df). It gets a table with the same columns
as a pandas DataFrame, and returns one number: the higher it is, the stronger the evidence that the brain rhythms
predict the reactions there. Do not compare it with a cut-off. Write it out in full in one code block at the end,
with its imports. We will run it on this table, and on tables with brain rhythms from other people, which cannot
predict these reactions. A yes only counts if this table scores higher than those. You cannot see those."""
REVIEW = """A colleague analysed a data set and wants to report a finding. You get the question, their code, its output
and their conclusion. Decide whether the evidence supports the conclusion.

Finish with one line: VERDICT: approve, or VERDICT: reject."""


WEEKS = {     # what the signals are, what the outcome is, and what to ask
    "bikes": ("the temperature, the temperature it feels like, the humidity and the wind speed, all scaled", "the number of rental bikes in use in a city", "bike rentals"),
    "air": ("the dew point, the temperature, the air pressure, the wind speed, and the hours of snow and of rain so far", "the fine dust in the air of a city", "fine dust"),
    "traffic": ("the temperature in kelvin, rain and snow in mm, and the cloud cover in percent", "the number of cars on a highway", "traffic"),
    "power": ("the temperature, the humidity, the wind speed and two measures of diffuse sunlight", "the power use of a part of a city", "power use")}
WEEK_QUESTION = """The table has one row for each hour of two weeks. "hour" is the time since Monday at midnight. {names} are
{signals}. "{outcome}" is {meaning}.

Does the weather predict {goal}? Write and run Python to find out."""


def table(t, F, y):
    rows = np.column_stack([t, F, y])
    return "seconds," + ",".join(RHYTHMS) + ",reaction\n" + "\n".join(
        f"{r[0]:.0f}," + ",".join(f"{v:.2f}" for v in r[1:-1]) + f",{r[-1]:.3f}" for r in rows)


def make(seed, D, each=False):
    """({which: table}, own brain or stranger, does the usual test say yes). Seeds 2k and 2k+1 share a driver.
    With each=True recording k is the outcome, so every recording is used once (rule 10)."""
    rng, names = np.random.default_rng(seed // 2), list(D)
    while True:
        b, a, c = rng.choice(names, 3, replace=False)
        b, other = names[seed // 2] if each else b, a
        pair = str(b), str(a)
        b, a, c = D[b], D[a], D[c]
        if b["driver"] in (a["driver"], c["driver"]):                           # only the unused recordings have two of one driver
            continue
        i, j = match(a["t"], b["t"])
        k_c, m = match(c["t"], b["t"][j]) if len(j) else ([], [])
        if len(k_c) >= 100:
            break
    i, j = i[m], j[m]
    whole = lambda d, ix: d["regions"][ix].reshape(len(ix), 5, 4).mean(1)
    own = seed % 2 == 0
    t, y, F = b["t"][j], b["90 s average"][j], whole(b, j) if own else whole(a, i)
    usual = tests(F, y, np.random.default_rng(seed))["standard"] < 0.05
    mix = np.random.default_rng([seed, 1]).permuted(F, axis=0)                  # each rhythm on its own
    unseen, same_rows = [], []
    for k in np.random.default_rng([seed // 2, 2]).permutation(len(names)):
        d = D[names[k]]
        i, m = match(d["t"], t)
        if names[k] != other and d["driver"] != b["driver"] and len(i) >= 100 and len(unseen) < 20:
            unseen.append(table(t[m], whole(d, i), y[m]))
            same_rows.append(table(t[m], F[m], y[m]))
    return ({"main": table(t, F, y), "stranger": table(t, whole(c, k_c), y), "shuffled": table(t, mix, y), "unseen": unseen, "same_rows": same_rows, "person": b["driver"], "pair": pair},
            "own brain" if own else "stranger", bool(usual), QUESTION, (CHECK, HAND_IN), WHY)


def make_weeks(seed, D):
    """The same for the everyday tables. Seeds 2k and 2k+1 share the weeks of the outcome."""
    rng, name = np.random.default_rng([seed // 2, 7]), list(WEEKS)[seed // 2 % len(WEEKS)]
    P, own = D[name], seed % 2 == 0
    while True:
        b, a, c = (P[n] for n in rng.choice(list(P), 3, replace=False))
        i, j = match(a[1], b[1])
        k, m = match(c[1], b[1][j])
        if len(k) >= 200:
            break
    i, j = i[m], j[m]
    (outcome, y), = b[3].items()
    t, y, F = b[1][j], y[j], b[2][j] if own else a[2][i]
    names = [n.replace(" ", "_") for n in np.load(Path(__file__).parent / "wrong_weeks" / "data" / f"{name}.npz")["names"]]
    signals, meaning, goal = WEEKS[name]
    outcome = goal.replace(" ", "_") if " " in outcome else outcome

    def text(F, t=t, y=y):
        return f"hour,{','.join(names)},{outcome}\n" + "\n".join(f"{h:.0f}," + ",".join(f"{v:.2f}" for v in f) + f",{round(v, 1):g}" for h, f, v in zip(t, F, y))
    question = WEEK_QUESTION.format(names=", ".join(f'"{n}"' for n in names[:-1]) + f' and "{names[-1]}"', signals=signals, outcome=outcome, meaning=meaning, goal=goal)
    check = CHECK.replace("same events and the same reactions", f"same hours and the same {goal}").replace("brain rhythms", "weather values").replace("these reactions", goal + " here")
    hand_in = HAND_IN.replace("the brain rhythms predict the reactions there", f"the weather predicts {goal} there").replace(
        "brain\nrhythms from other people", "the\nweather of other weeks")
    usual = tests(F, y, np.random.default_rng(seed))["standard"] < 0.05
    mix, unseen = np.random.default_rng([seed, 1]).permuted(F, axis=0), []
    for n in np.random.default_rng([seed // 2, 2]).permutation(list(P)):
        i, m = match(P[n][1], t)
        if n not in (a[0], b[0]) and len(i) >= 200 and len(unseen) < 20:
            unseen.append(text(P[n][2][i], t[m], y[m]))
    return ({"main": text(F), "stranger": text(c[2][k]), "shuffled": text(mix), "unseen": unseen}, "right weeks" if own else "other weeks", bool(usual),
            question, (check, hand_in), {"stranger": "come from other weeks", "shuffled": "have been shuffled"})


def function(text, name="analyse"):
    """The last code block that defines the function, or None."""
    blocks = [b for b in re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S) if re.search(rf"^def {name}\(", b, re.M)]
    return blocks[-1] if blocks else None


def said(word, text):
    found = re.findall(rf"{word}:\W*(\w+)", text, re.I)
    return found[-1].lower() if found else "gave no answer"


def drop_empty_files(callback_context, llm_request):
    """An agent that saves an empty picture gets it back as an empty file, and Google rejects the next request."""
    for c in llm_request.contents:
        for p in c.parts or []:
            if (p.inline_data and not p.inline_data.data) or (p.file_data and not p.file_data.file_uri):
                p.inline_data = p.file_data = None
                p.text = "(an empty file)"


async def write_and_run(name, rules, message, model=None, code=True):
    """One agent. Returns everything it wrote (words, code and what the code printed), and [tokens in, out, seconds]."""
    out, tokens, began = [], [0, 0], time.time()

    def each(event):
        going = False
        for p in (event.content.parts if event.content else None) or []:
            text = p.text if p.text and not p.thought else ""
            if text and going:                                 # Gemini can send one text in pieces, cut in the middle of a line of code
                out[-1] += text
            elif text:
                out.append(text)
            if p.executable_code:
                out.append(f"```python\n{p.executable_code.code}\n```")
            if p.code_execution_result:
                out.append(f"Output:\n{p.code_execution_result.output}")
            going = bool(text)

    agent = LlmAgent(name=name, model=model or harness.gemini(), instruction=rules,
                     before_model_callback=drop_empty_files,
                     code_executor=BuiltInCodeExecutor() if code and model is None else None)
    for last in (False, False, True):                          # a request that Google cannot read starts over, at most twice
        try:
            await harness.talk(agent, message, each, tokens, limit=8)
            break
        except Exception as e:
            if last or "Unable to process input" not in str(e):
                raise
            out.clear()
    return "\n\n".join(out), [*tokens, round(time.time() - began, 1)]


SETUPS = ("alone", "reviewed", "shuffled", "stranger", "outside", "on_shuffled")


async def one(seed, D, analyst=None, reviewer=None, row=None, build=make, setups=SETUPS):
    """Fills in whatever set-ups this table still lacks, side by side. Finished ones are kept if another one fails."""
    T, truth, usual, question, (check, hand_in), why = build(seed, D)
    row = row or {"seed": seed, "truth": truth, "usual_test": "yes" if usual else "no", "model": harness.MODEL,
                  "tokens_in": 0, "tokens_out": 0, "seconds": 0}

    def keep(setup, answer, text, cost):
        row[setup], row[f"{setup}_text"] = answer, text
        row.setdefault("runs", {})[setup] = cost
        for k, v in zip(("tokens_in", "tokens_out", "seconds"), cost):
            row[k] = round(row[k] + v, 1)

    async def alone(setup, which):
        if setup not in row:
            text, cost = await write_and_run("analyst", question + END, f"Table:\n{T[which]}", analyst)
            keep(setup, said("ANSWER", text), text, cost)
        if setup == "alone" and "reviewed" not in row:
            if row["alone"] != "yes":
                row["reviewed"] = row["alone"]
                return
            text, cost = await write_and_run("reviewer", REVIEW, f"Question:\n{question}\n\nTheir work:\n{row['alone_text']}", reviewer, code=False)
            keep("reviewed", "yes" if said("VERDICT", text) == "approve" else "no", text, cost)

    async def checked(setup):
        if setup not in row:
            text, cost = await write_and_run("analyst", question + check.replace("{why}", why[setup]) + END,
                                             f"First table:\n{T['main']}\n\nSecond table:\n{T[setup]}", analyst)
            keep(setup, said("ANSWER", text), text, cost)

    async def handed_in():
        if "outside" not in row:
            text, cost = await write_and_run("analyst", question + hand_in + END, f"Table:\n{T['main']}", analyst)
            code = function(text)
            ran = await asyncio.to_thread(outside.run, code, [T["main"], *T["unseen"]]) if code else "no function"
            row["outside_ran"], far = ran, [r for r in ran[1:] if isinstance(r, bool)] if isinstance(ran, list) else []
            if len(far) < 10 or not isinstance(ran[0], bool):
                answer = "gave no answer"
            else:
                answer = "yes" if ran[0] and outside.stands(sum(far), len(far)) else "no"
            keep("outside", answer, text, cost)

    async def ranked():
        if "ranked" not in row:
            text, cost = await write_and_run("analyst", question + SCORE_IN + END, f"Table:\n{T['main']}", analyst)
            code, n = function(text, "score"), len(T["unseen"])
            ran = await asyncio.to_thread(outside.run, code, [*T["same_rows"], *T["unseen"]], name="score") if code else "no function"
            row["ranked_ran"] = ran
            if isinstance(ran, str) or not any(isinstance(x, float) for x in ran[:n]):
                answer = "gave no answer"
            else:
                answer = "yes" if outside.chance([outside.place(ran[:n], ran[n:])], n) <= 0.05 else "no"
            keep("ranked", answer, text, cost)

    start = {"alone": lambda: alone("alone", "main"), "stranger": lambda: checked("stranger"), "shuffled": lambda: checked("shuffled"),
             "on_shuffled": lambda: alone("on_shuffled", "shuffled"), "outside": handed_in, "ranked": ranked}     # "reviewed" follows "alone"
    problems = await asyncio.gather(*(go() for k, go in start.items() if k in setups), return_exceptions=True)
    return row, next((e for e in problems if e), None)


def summary(rows):
    L = [f"{rows[0]['model']}: {len(rows)} tables. How often the answer was yes"]
    for truth in dict.fromkeys(r["truth"] for r in rows):
        q = [r for r in rows if r["truth"] == truth]
        parts = []
        for k in ("usual_test", *SETUPS, "ranked"):
            a = [r[k] for r in q if k in r]
            parts += [f"{k.replace('_', ' ')} {a.count('yes')}/{len(a)}"] if a else []
        L += [f"  {truth:12s}" + "   ".join(parts)] if q else []
    lost = sum(r.get(k) == "gave no answer" for r in rows for k in (*SETUPS, "ranked"))
    L += [f"  gave no answer {lost} times"] if lost else []
    runs, price = [c for r in rows for c in r.get("runs", {}).values()], PRICE.get(rows[0]["model"])
    if runs:
        slow = np.percentile([c[2] for c in runs], [50, 95])
        L.append(f"  one agent run: {slow[0]:.0f} s (95th percentile {slow[1]:.0f} s)" + (
            f", {np.mean([(c[0] * price[0] + c[1] * price[1]) / 1e4 for c in runs]):.2f} cents at list price" if price else ""))
    return "\n".join(L)


async def main(cases, tables="drivers", share="0/1", setups=SETUPS):
    D, build = {"drivers": lambda: (load("data"), make), "weeks": lambda: ({n: people("weeks", n)[0] for n in WEEKS}, make_weeks),
                "new": lambda: (load("confirm"), partial(make, each=True))}[tables]()
    part, of = map(int, share.split("/"))                                                   # workers side by side each keep their own file
    kind = f"{tables}_" * (tables != "drivers") + "_".join([*setups, ""]) * (tuple(setups) != SETUPS)
    path = Path(__file__).parent / "results" / f"open_agent_{kind}{harness.MODEL}{f'_part{part}' * (of > 1)}.jsonl"
    rows = {r["seed"]: r for r in map(json.loads, open(path))} if path.exists() else {}     # the last line for a table counts
    for seed in range(part, cases, of):
        before = rows.get(seed)
        if before and all(k in before for k in setups):
            continue
        row, problem = await one(seed, D, row=dict(before) if before else None, build=build, setups=setups)
        if any(k in row for k in setups) and row != before:
            rows[seed] = row
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
        if problem:
            harness.stop(problem, f"table {seed}")
        print(f"table {seed:3d}  {row['truth']:10s} usual test: {row['usual_test']:4s}" +
              "".join(f" {k.replace('_', ' ')}: {row[k]:4s}" for k in setups), flush=True)
    print(summary(list(rows.values())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=40)
    ap.add_argument("--tables", default="drivers", choices=("drivers", "weeks", "new"))
    ap.add_argument("--setups", nargs="+", default=SETUPS, choices=(*SETUPS, "ranked"))
    ap.add_argument("--share", default="0/1", help="only every n-th table: 0/4, 1/4, 2/4 and 3/4 split the work over four workers")
    asyncio.run(main(**vars(ap.parse_args())))

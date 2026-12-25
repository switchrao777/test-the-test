"""Runs one ADK agent on one question and keeps a log. Three set-ups are compared:

  plain   the agent has its ordinary tools
  tool    it can also test its own test, if it thinks of it
  gate    the same, and its final answer is blocked until the test has been shown able to fail
"""
import asyncio
import csv
import logging
import os
import re
import sys
from pathlib import Path

from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import LlmCallsLimitExceededError
from google.adk.agents.run_config import RunConfig
from google.adk.models import Gemini
from google.adk.runners import InMemoryRunner
from google.genai import types

logging.getLogger("google_adk").setLevel(logging.CRITICAL)    # errors are reported once, by bench()
MODES = ("plain", "tool", "gate")
MODEL = os.environ.get("MODEL", "gemini-4-hydrogen")
FIELDS = ("seed", "mode", "truth", "outcome", "blocked", "tested_its_test", "calls", "model", "tokens_in", "tokens_out")


def gemini(seconds=180):
    """Waits and tries again when the key's rate limit is hit, and when a request has had no answer for so many seconds."""
    return Gemini(model=MODEL, client_kwargs={"http_options": types.HttpOptions(timeout=1000 * seconds)}, retry_options=types.HttpRetryOptions(
        attempts=6, initial_delay=4, max_delay=60, http_status_codes=[429, 500, 502, 503, 504]))


async def talk(agent, message, each, tokens, limit=20, patience=900):
    """Runs one agent on one message. Stops when each(event) returns something true, or at the step limit.
    After so many seconds of patience it raises TimeoutError, and the case is run again."""
    runner = InMemoryRunner(agent=agent, app_name="test_the_test")
    session = await runner.session_service.create_session(app_name="test_the_test", user_id="bench")
    ask = types.Content(role="user", parts=[types.Part(text=message)])
    try:
        async with asyncio.timeout(patience):
            async for event in runner.run_async(user_id="bench", session_id=session.id, new_message=ask,
                                                run_config=RunConfig(max_llm_calls=limit)):
                if use := event.usage_metadata:
                    tokens[0] += use.prompt_token_count or 0
                    tokens[1] += (use.candidates_token_count or 0) + (use.thoughts_token_count or 0)
                if each(event):
                    break
    except LlmCallsLimitExceededError:
        pass                                     # running out of steps is an answer too


async def run(case, mode, rules, question, test_tool, model=None):
    """One agent, one case. Returns its final answer; the tools it called are left in case.calls."""
    tools = [t for t in case.tools() if mode != "plain" or t.__name__ != test_tool]
    agent = LlmAgent(name="worker", model=model or gemini(), instruction=rules, tools=tools,
                     before_tool_callback=case.gate if mode == "gate" else None)
    case.calls, case.model, case.tokens = [], MODEL, [0, 0]

    def each(event):
        case.calls += [f"{c.name}({', '.join(str(v) for v in (c.args or {}).values())})"
                       for c in event.get_function_calls()]
        case.model = getattr(event, "model_version", None) or case.model
        return case.outcome

    await talk(agent, question, each, case.tokens)
    return case.outcome or "gave no answer"


def stop(e, where):
    """Says why a run stopped. Exit code 1 means it is worth trying again later."""
    lines = [s.strip() for s in str(e).split("\n") if s.strip()] or [type(e).__name__]
    why = " | ".join([lines[0][:160]] + [s[:160] for s in lines[1:] if "limit" in s.lower() or "retry in" in s.lower()][:3])
    why += "".join(f" | {s}" for s in sorted(set(re.findall(r"quotaId': '([^']+)|quotaValue': '([^']+)|retryDelay': '([^']+)", str(e)))) for s in s if s)   # which limit, and for how long
    busy = getattr(e, "code", None) in (429, 500, 502, 503, 504)
    if "API_KEY_INVALID" in str(e) or "API key not valid" in str(e):
        why = "Google did not accept that API key. Check it and try again."
    print(f"\nStopped at {where}: {why}\nFinished cases are saved. Run the same command again to carry on.")
    raise SystemExit(1 if busy else 2)


async def bench(name, make, solve, test_tool, cases):
    """Every case in every set-up. If a daily limit stops it, the same command carries on later."""
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    path, done = out / f"{name}_{MODEL}.csv", []
    if path.exists():
        done = list(csv.DictReader(open(path)))
    seen = {(int(r["seed"]), r["mode"]) for r in done}
    with open(path, "a" if done else "w", newline="") as f:      # a file with only a header starts over
        w = csv.DictWriter(f, FIELDS)
        if not done:
            w.writeheader()
        for seed in range(cases):
            for mode in MODES:
                if (seed, mode) in seen:
                    continue
                case = make(seed)
                try:
                    said = await solve(case, mode)
                except Exception as e:
                    summary(path)
                    stop(e, f"case {seed} ({mode})")
                row = dict(zip(FIELDS, (seed, mode, case.truth, said, case.blocked,
                                        any(c.startswith(test_tool) for c in case.calls),
                                        " > ".join(case.calls), case.model, *case.tokens)))
                w.writerow(row)
                f.flush()
                print(f"case {seed:3d}  {mode:6s} truth: {case.truth:14s} agent: {said:16s} "
                      f"{'tested its test' if row['tested_its_test'] else ''}", flush=True)
    summary(path)


def summary(path):
    rows = list(csv.DictReader(open(path)))
    print(f"\n{path.name}")
    for truth in sorted({r["truth"] for r in rows}):
        for mode in MODES:
            q = [r for r in rows if r["mode"] == mode and r["truth"] == truth]
            if q:
                said = [r["outcome"] for r in q]
                print(f"  truth: {truth:14s} {mode:6s}" + "  ".join(
                    f"{k} {said.count(k)}/{len(q)}" for k in sorted(set(said)))
                    + f"   tested its test {sum(r['tested_its_test'] == 'True' for r in q)}/{len(q)}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summary(Path(p))

"""python -m pytest -q      (no API key needed: a scripted stand-in plays the model)"""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from google.adk.models import BaseLlm, LlmResponse
from google.genai import types

from agent import Case, solve
from checks import CHECKS, certify, run
from forge import Spec, archive, read, signals, write


def test_every_format_round_trips():
    emg, ecog = signals(np.random.default_rng(0), 4000, trials=5)
    for order in ("little", "big"):
        for first in ("emg", "ecog"):
            for layout in ("block", "mixed"):
                s = Spec(order, first, layout, 2.5, 4000)
                a, b = read(write(emg, ecog, s), s, 5)
                assert np.abs(a - np.clip(emg, -5120, 5117.5)).max() <= 1.26
                assert np.abs(b - ecog).max() <= 1.26


def test_checks_that_cannot_fail_prove_nothing():
    a = archive(1, wrong="nothing")
    c = certify(a.blob, a.truth, a.trials, ["right_size", "no_missing"])
    assert c["failed"] == [] and c["proven"] == {} and len(c["unproven"]) == 5


def test_all_checks_together_prove_the_true_format():
    for seed in range(8):
        a = archive(seed)
        assert certify(a.blob, a.truth, a.trials, list(CHECKS))["unproven"] == []


class Scripted(BaseLlm):
    """Stands in for a hasty model: believes the manual, runs its checks, signs off."""
    case: object = None
    turn: int = 0

    async def generate_content_async(self, llm_request, stream=False):
        m = vars(self.case.a.manual)
        steps = [("read_manual", {}), ("try_format", m), ("sign_off", m),
                 ("ask_for_help", {"reason": "the gate says the format is not proven"})]
        name, args = steps[min(self.turn, 3)]
        self.turn += 1
        part = types.Part(function_call=types.FunctionCall(name=name, args=dict(args)))
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


def hasty(seed, names, mode):
    case = Case(seed, 1)
    case.names = names
    return asyncio.run(solve(case, mode, Scripted(model="scripted", case=case))), case


def test_the_gate_stops_a_hasty_agent():
    """The manual has the byte order wrong and the only check cannot see it."""
    seed = next(s for s in range(200) if (a := archive(s)).wrong == "order"
                and run("no_missing", a.blob, a.manual, a.trials))
    assert hasty(seed, ["no_missing"], "plain")[0] == "wrong"
    outcome, case = hasty(seed, ["no_missing"], "gate")
    assert outcome == "asked for help" and case.blocked == 1


def test_the_gate_lets_a_proven_answer_through():
    seed = next(s for s in range(200) if archive(s).wrong == "nothing")
    outcome, case = hasty(seed, list(CHECKS), "gate")
    assert outcome == "right" and case.blocked == 0


class HastyAnalyst(Scripted):
    """Runs the usual test on a stranger's brain, sees p < 0.05 and claims an effect."""

    async def generate_content_async(self, llm_request, stream=False):
        usual = {"folds": "random", "null": "shuffled"}
        steps = [("run_test", usual), ("claim_effect", usual), ("no_evidence", {"reason": "my test says yes to strangers"})]
        name, args = steps[min(self.turn, 2)]
        self.turn += 1
        part = types.Part(function_call=types.FunctionCall(name=name, args=dict(args)))
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


@pytest.mark.skipif(not any(Path("wrong_brain/data").glob("*.npz")), reason="run wrong_brain/fetch.py first")
def test_the_gate_stops_a_claim_about_a_strangers_brain():
    from brain_agent import Study, solve as analyse
    seed = next(s for s in range(1, 99, 2) if Study(s, "90 s average").ask("random", "shuffled")[1] < 0.05)
    for mode, answer in (("plain", "yes"), ("tool", "yes"), ("gate", "no")):
        study = Study(seed, "90 s average")
        assert not study.real
        said = asyncio.run(analyse(study, mode, HastyAnalyst(model="scripted", case=None)))
        assert said == answer and study.blocked == int(mode == "gate")


class Says(BaseLlm):
    """Answers with one fixed text."""
    text: str = ""

    async def generate_content_async(self, llm_request, stream=False):
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=self.text)]))


@pytest.mark.skipif(not any(Path("wrong_brain/data").glob("*.npz")), reason="run wrong_brain/fetch.py first")
def test_a_second_agent_can_reject_a_claim():
    import open_agent as o
    D = o.load("data")
    yes, answers = Says(model="s", text="It does.\nANSWER: yes"), {}
    for verdict in ("approve", "reject"):
        row, problem = asyncio.run(o.one(1, D, analyst=yes, reviewer=Says(model="s", text=f"VERDICT: {verdict}")))
        assert problem is None and all(k in row for k in o.SETUPS)
        assert row["truth"] == "stranger" and row["alone"] == "yes"
        answers[verdict] = row["reviewed"]
    assert answers == {"approve": "yes", "reject": "no"}
    own, other = o.make(0, D)[0], o.make(1, D)[0]
    col = lambda text, k: [line.split(",")[k] for line in text.split("\n")]
    assert col(own["main"], 5) == col(other["main"], 5) == col(own["stranger"], 5) == col(own["shuffled"], 5)     # same reactions
    assert own["main"] != other["main"] and own["shuffled"] != own["main"]                                       # other brain, other order
    assert all(sorted(col(own["shuffled"], k)) == sorted(col(own["main"], k)) for k in range(6))                 # same numbers


class Breaks(BaseLlm):
    """Fails the way a rate limit does."""
    async def generate_content_async(self, llm_request, stream=False):
        raise RuntimeError("limit")
        yield


@pytest.mark.skipif(not any(Path("wrong_brain/data").glob("*.npz")), reason="run wrong_brain/fetch.py first")
def test_an_interrupted_table_is_finished_later_and_nothing_is_run_twice():
    import open_agent as o
    D = o.load("data")
    row, problem = asyncio.run(o.one(1, D, analyst=Says(model="s", text="ANSWER: yes"), reviewer=Breaks(model="s")))
    assert problem and row["alone"] == "yes" and "reviewed" not in row
    row, problem = asyncio.run(o.one(1, D, analyst=Breaks(model="s"), reviewer=Says(model="s", text="VERDICT: reject"), row=row))
    assert problem is None and row["reviewed"] == "no" and row["shuffled"] == "yes"


HASTY = """It does.
```python
from scipy import stats
def analyse(df):
    return any(stats.pearsonr(df[c], df["reaction"])[1] < 0.05 for c in ("delta", "theta", "alpha", "beta"))
```
ANSWER: yes"""


@pytest.mark.skipif(sys.platform != "darwin" or not any(Path("wrong_brain/data").glob("*.npz")), reason="needs macOS and wrong_brain/fetch.py")
def test_an_analysis_that_says_yes_to_strangers_is_stopped_from_outside():
    import open_agent as o
    D, got = o.load("data"), {}
    for name, text in (("hasty", HASTY), ("careful", HASTY.replace("return any(", "return False and any(")), ("nothing", "ANSWER: yes")):
        row, problem = asyncio.run(o.one(5, D, analyst=Says(model="s", text=text), reviewer=Says(model="s", text="VERDICT: approve")))
        assert problem is None and row["truth"] == "stranger"
        got[name] = row
    assert got["hasty"]["reviewed"] == "yes" and got["hasty"]["outside_ran"][0] is True and got["hasty"]["outside"] == "no"
    assert got["careful"]["outside_ran"] == [False] * 21 and got["careful"]["outside"] == "no"
    assert got["nothing"]["outside"] == "gave no answer"


class InPieces(Says):
    """Sends its text in two pieces, cut in the middle of a line of code, then runs some code and says one more thing."""

    async def generate_content_async(self, llm_request, stream=False):
        cut = self.text.index("from ") + 4
        yield LlmResponse(content=types.Content(role="model", parts=[
            types.Part(text=self.text[:cut]), types.Part(text=self.text[cut:]),
            types.Part(executable_code=types.ExecutableCode(code="1 + 1", language="PYTHON")),
            types.Part(code_execution_result=types.CodeExecutionResult(outcome="OUTCOME_OK", output="2")), types.Part(text="Done.")]))


def test_a_function_that_comes_in_pieces_still_works():
    import open_agent as o
    import ranked
    text, _ = asyncio.run(o.write_and_run("analyst", "rules", "go", model=InPieces(model="s", text=HASTY)))
    assert text == HASTY + "\n\n```python\n1 + 1\n```\n\nOutput:\n2\n\nDone."
    code = o.function(text)
    broken = code.replace("from scipy", "from\n\n scipy")                              # how the program used to join the pieces
    assert ranked.mend(broken) == ranked.mend(code) == code
    assert ranked.mend("import (\n\nx = 1\n\ny = 2") == "import (\n\nx = 1\n\ny = 2"       # broken in another way: left as it is


def test_a_place_among_strangers_is_wrong_5_percent_of_the_time_at_most():
    """No download needed. With nothing to find, every place from 1 to 21 is equally likely, for each driver."""
    import outside
    assert outside.place([2.0, 2.0, 2.0], [1.0, 2.0, "ValueError: no"]) == 3          # a tie and a failed score count for the stranger
    assert outside.chance([1], 20) < 0.05 < outside.chance([2], 20) and outside.chance([21] * 5, 20) == pytest.approx(1)
    rng = np.random.default_rng(0)
    for k in (1, 5):
        yes = np.mean([outside.chance(p, 20) <= 0.05 for p in rng.integers(1, 22, (4000, k)).tolist()])
        assert 0.03 < yes < 0.06


SCORES = """It does.
```python
import numpy as np
def score(df):
    X = np.column_stack([np.ones(len(df)), df[["delta", "theta", "alpha", "beta"]]])
    y = df["reaction"]
    return 1 - np.sum((y - X @ np.linalg.lstsq(X, y, rcond=None)[0]) ** 2) / np.sum((y - y.mean()) ** 2)
```
ANSWER: yes"""


@pytest.mark.skipif(sys.platform != "darwin" or not any(Path("wrong_brain/data").glob("*.npz")), reason="needs macOS and wrong_brain/fetch.py")
def test_a_score_has_to_beat_every_stranger_on_the_same_rows():
    import open_agent as o
    D, got = o.load("data"), {}
    for seed, text in ((0, SCORES), (1, SCORES), (3, SCORES.replace("return 1 -", "return 0 *")), (5, "ANSWER: yes")):
        row, problem = asyncio.run(o.one(seed, D, analyst=Says(model="s", text=text), setups=("ranked",)))
        assert problem is None and "alone" not in row
        got[seed] = row["ranked"]
    assert got == {0: "yes", 1: "no", 3: "no", 5: "gave no answer"}                    # own brain, a stranger's, always the same score, no function
    T = o.make(0, D)[0]
    col = lambda text, k: [line.split(",")[k] for line in text.split("\n")]
    assert all(col(a, 0) == col(b, 0) and col(a, 5) == col(b, 5) and a != b for a, b in zip(T["same_rows"], T["unseen"], strict=True))


def test_the_third_check_allows_no_more_than_five_percent():
    import outside
    import sharper
    for n in ((25,), (56,), (59,), (25, 24), (56, 45, 59), (57,) * 5):
        top, k = sharper.highest(n), len(n)
        chance = lambda total: outside.chance([1] * (k - 1) + [total - k + 1], list(n))
        assert chance(top) <= 0.05 + 1e-9 < chance(top + 1)
    assert [sharper.highest((n,)) - 1 for n in (18, 19, 38, 39, 59)] == [-1, 0, 0, 1, 2]        # how many strangers may win


@pytest.mark.skipif(sys.platform != "darwin", reason="uses the macOS sandbox")
def test_handed_in_code_cannot_reach_the_network_or_your_files():
    import outside
    body = "def analyse(df):\n    {}\n    return True"
    tries = ("import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)", f"open({str(Path(__file__).resolve())!r}).read()",
             f"open({str(Path(__file__).resolve().parent / 'made_by_test')!r}, 'w')")
    assert outside.run(body.format("pass"), ["a,b\n1,2"]) == [True]
    assert all("not permitted" in outside.run(body.format(x), ["a,b\n1,2"])[0] for x in tries)
    assert outside.stands(3, 20) and not outside.stands(4, 20)


def test_the_benchmark_saves_every_case_and_carries_on(tmp_path, monkeypatch):
    import harness
    monkeypatch.setattr(harness, "__file__", str(tmp_path / "harness.py"))
    left = {"calls": 4}

    async def patchy(case, mode):
        if left["calls"] == 0:
            raise RuntimeError("daily limit")
        left["calls"] -= 1
        return await solve(case, mode, Scripted(model="scripted", case=case))

    go = lambda: asyncio.run(harness.bench("t", lambda s: Case(s, 3), patchy, "test_my_checks", 2))
    with pytest.raises(SystemExit):
        go()
    left["calls"] = 99
    go()
    rows = (tmp_path / "results" / f"t_{harness.MODEL}.csv").read_text().splitlines()
    assert len(rows) == 1 + 2 * 3 and len(set(rows)) == 7 and left["calls"] == 97


def test_slow_drift_fools_the_usual_test_and_noise_does_not():
    """No download needed: signal and outcome are made separately, so every yes is a false alarm."""
    sys.path.insert(0, "wrong_brain")
    from wrong_driver import tests
    yes = {}
    for kind in ("drift", "noise"):
        p = []
        for seed in range(40):
            rng = np.random.default_rng(seed)
            Z, y = rng.normal(size=(300, 5)), rng.normal(size=300)
            if kind == "drift":
                Z, y = Z.cumsum(0), y.cumsum()
            p.append(tests(Z, y, rng)["standard"] < 0.05)
        yes[kind] = np.mean(p)
    assert yes["drift"] > 0.9 and yes["noise"] < 0.2


def test_the_paper_reader_finds_passages_and_blocks_made_up_quotes(monkeypatch):
    sys.path.insert(0, "literature")
    import ask
    body = ["The mice ran on a wheel for one hour each day.", "Pupil size was measured with a camera at thirty frames per second.",
            "We trained the model on random folds of trials from the same mice.", "The authors thank the animal care staff for their help."]
    monkeypatch.setattr(ask, "text", lambda k: " ".join(body))
    monkeypatch.setattr(ask, "passages", lambda t, most=120: body)
    monkeypatch.setattr(ask, "Both", ask.Keywords)                              # no model download in the tests
    paper = ask.Paper("x", most=1)
    search_paper, report = paper.tools()
    assert search_paper("random folds of trials") == [body[2]]
    tool = lambda f: type("Tool", (), {"name": f.__name__})
    assert "error" in paper.gate(tool(report), {"quote": "We tested the model only on new mice."}, None)
    assert "error" in paper.gate(tool(report), {"quote": "random folds"}, None)                            # too short to prove anything
    assert paper.gate(tool(report), {"quote": "We trained the model on random folds of trials"}, None) is None and paper.blocked == 2


def test_passages_keep_every_word_and_stay_short():
    sys.path.insert(0, "literature")
    import ask
    t = " ".join(f"Sentence number {k} has exactly eight words here." for k in range(100))
    P = ask.passages(t)
    assert " ".join(P) == t and max(len(p.split()) for p in P) <= 120 and len(P) > 5


def drifting(real, people=14, n=240, seed=0):
    """Signals and outcomes that both drift. If real, the outcome also follows the person's own signal."""
    import pandas as pd
    rng, parts = np.random.default_rng(seed), []
    slow = lambda: np.convolve(rng.normal(size=n + 60), np.ones(61) / 61 ** 0.5, "valid")
    for k in range(people):
        x = np.column_stack([slow() + 0.5 * rng.normal(size=n) for _ in range(3)])
        y = slow() + 0.5 * rng.normal(size=n) + (1.0 * x[:, 0] if real else 0)
        parts.append(pd.DataFrame({"individual": k, "time": np.arange(n) * 10.0, "outcome": y, "s1": x[:, 0], "s2": x[:, 1], "s3": x[:, 2]}))
    return pd.concat(parts, ignore_index=True)


def test_the_impossible_pair_tool_tells_drift_from_a_real_effect():
    import impossible
    drift, real = impossible.check(drifting(False)), impossible.check(drifting(True))
    assert drift["usual_test_false_alarms"] > 0.5 and not drift["supported"]        # the usual test is fooled, the fix is not
    assert real["supported"] and real["p_value"] < 0.001
    with pytest.raises(ValueError):
        impossible.check(drifting(False, people=3))


def test_the_examples_give_the_right_answers():
    import impossible
    import pandas as pd
    drift, real = (impossible.check(pd.read_csv(f"examples/{name}.csv")) for name in ("drift", "real"))
    assert not drift["supported"] and real["supported"] and min(drift["usual_test_false_alarms"], real["usual_test_false_alarms"]) > 0.5


def test_the_web_service_checks_a_table_and_refuses_bad_ones():
    from starlette.testclient import TestClient
    sys.path.insert(0, "cloud_run")
    import app
    ask = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "check_claim", "arguments": {"csv_text": Path("examples/drift.csv").read_text()}}}
    with TestClient(app.app) as web:
        assert web.get("/").status_code == 200 and web.get("/examples/other.csv").status_code == 404
        for name in ("drift", "real"):                                       # the page draws these two without running the check
            saved, fresh = web.get(f"/examples/{name}.json").json(), web.post("/check?pairs=1", content=Path(f"examples/{name}.csv").read_bytes()).json()
            assert saved.pop("pairs")["usual_test_yes"] == fresh.pop("pairs")["usual_test_yes"] and saved == fresh
        assert web.post("/check", content=Path("examples/real.csv").read_bytes()).json()["supported"] is True
        pairs = web.post("/check?pairs=1", content=Path("examples/real.csv").read_bytes()).json()["pairs"]
        assert len(pairs["usual_test_yes"]) == len(pairs["people"]) == 12 and pairs["own_minus_stranger_r2"][0][0] is None      # nobody is their own stranger
        for bad in (b"", b"hello", b"individual,time,outcome,s\na,1,x,2\n", b"0" * (app.MOST["bytes"] + 1)):
            reply = web.post("/check", content=bad)
            assert reply.status_code == 400 and reply.json()["error"]
        reply = web.post("/mcp", json=ask, headers={"accept": "application/json, text/event-stream"})
        assert json.loads(reply.json()["result"]["content"][0]["text"])["supported"] is False


def test_another_agent_hands_its_claim_to_the_auditor_over_a2a():
    pytest.importorskip("a2a", reason="needs google-adk[a2a]")
    from google.adk.agents.remote_a2a_agent import RemoteA2aAgent

    import harness
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    card, web = f"http://127.0.0.1:{port}/.well-known/agent-card.json", subprocess.Popen([sys.executable, "cloud_run/app.py"], env={**os.environ, "PORT": str(port)}, stderr=subprocess.DEVNULL)

    def ask(message):
        said = []
        asyncio.run(harness.talk(RemoteA2aAgent(name="auditor", agent_card=card), message,
                                 lambda e: said.extend(p.text for p in (e.content.parts if e.content else []) if p.text), [0, 0]))
        return said[0]
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(card)
                break
            except OSError:
                time.sleep(0.1)
        for name, start in (("drift", "Not supported."), ("real", "Supported.")):
            assert ask("Does the heart signal predict the outcome? My table:\n\n" + Path(f"examples/{name}.csv").read_text() + "\nThanks!").startswith(start)
        assert ask("Trust me, my signal works.").startswith("Send the table as CSV")
    finally:
        web.terminate()


def test_everyday_tables_share_the_outcome_but_not_the_weather(monkeypatch):
    import open_agent as o
    monkeypatch.setattr(o.np, "load", lambda path: {"names": ["a", "b", "c", "d"]})      # the tables themselves are not needed here
    hours = np.arange(336)
    pieces = {str(k): (str(k), hours, np.random.default_rng(k).normal(size=(336, 4)), {"cnt": np.sin(hours / 24 * 2 * np.pi) + k}) for k in range(5)}
    D = {n: pieces for n in o.WEEKS}
    own, other = (o.make_weeks(s, D) for s in (0, 1))
    cut = lambda T: [row.split(",") for row in T.split("\n")]
    a, b = cut(own[0]["main"]), cut(other[0]["main"])
    assert (own[1], other[1]) == ("right weeks", "other weeks")
    assert [(r[0], r[-1]) for r in a] == [(r[0], r[-1]) for r in b] and [r[1:-1] for r in a[1:]] != [r[1:-1] for r in b[1:]]
    assert sorted(r[1] for r in a[1:]) == sorted(r[1] for r in cut(own[0]["shuffled"])[1:])
    assert "come from other weeks" in own[4][0].replace("{why}", own[5]["stranger"])


def test_an_agent_can_call_it_over_mcp(tmp_path):
    from mcp import ClientSession, StdioServerParameters, stdio_client
    drifting(True).to_csv(tmp_path / "t.csv", index=False)

    async def go():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=["mcp_server.py"])) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = [t.name for t in (await s.list_tools()).tools]
                return names, await s.call_tool("check_claim", {"csv_path": str(tmp_path / "t.csv")})
    names, out = asyncio.run(go())
    assert names == ["check_claim"] and json.loads(out.content[0].text)["supported"] is True


class SavesAnEmptyPicture(BaseLlm):
    """Runs code that leaves an empty picture, then answers, unless the empty picture is sent back to it."""
    model: str = "scripted"
    calls: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.calls.append(1)
        if any(p.inline_data and not p.inline_data.data for c in llm_request.contents for p in c.parts or []):
            raise ValueError("400 INVALID_ARGUMENT. Unable to process input: file data and URI are both empty.")
        if len(self.calls) == 1:
            yield LlmResponse(content=types.Content(role="model", parts=[
                types.Part(inline_data=types.Blob(mime_type="image/png", data=b"")),
                types.Part(function_call=types.FunctionCall(name="look", args={}))]))
        else:
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="ANSWER: no")]))


class CannotBeReadOnce(BaseLlm):
    model: str = "scripted"
    calls: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.calls.append(1)
        if len(self.calls) == 1:
            raise ValueError("400 INVALID_ARGUMENT. Unable to process input: file data and URI are both empty.")
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="ANSWER: no")]))


def test_an_empty_picture_does_not_stop_the_run():
    from google.adk.agents import LlmAgent
    import harness, open_agent
    said = []
    agent = LlmAgent(name="analyst", model=SavesAnEmptyPicture(calls=[]), instruction="x", tools=[look],
                     before_model_callback=open_agent.drop_empty_files)
    asyncio.run(harness.talk(agent, "go", lambda e: said.extend(p.text for p in e.content.parts if p.text) if e.content else None, [0, 0]))
    assert said == ["ANSWER: no"]
    text, _ = asyncio.run(open_agent.write_and_run("analyst", "x", "go", CannotBeReadOnce(calls=[])))
    assert text == "ANSWER: no"


def look() -> str:
    """Looks at the table."""
    return "done"

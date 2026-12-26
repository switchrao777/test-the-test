# Test the Test

**Evals and guardrails for AI data agents. Ask an analysis a question whose answer must be no. If it keeps saying yes, the analysis is broken, not the world.**

### [Try it live](https://test-the-test-933706116864.us-east1.run.app)

[![tests](https://github.com/switchrao777/test-the-test/actions/workflows/tests.yml/badge.svg)](https://github.com/switchrao777/test-the-test/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Google ADK](https://img.shields.io/badge/Google-ADK-4285F4?logo=google&logoColor=white)
![Gemini API](https://img.shields.io/badge/Gemini-API-8E75B2?logo=googlegemini&logoColor=white)
![BigQuery](https://img.shields.io/badge/Google%20Cloud-BigQuery-669DF6?logo=googlebigquery&logoColor=white)
![Cloud Run](https://img.shields.io/badge/Cloud%20Run-live-4285F4?logo=googlecloud&logoColor=white)
![A2A](https://img.shields.io/badge/A2A-agent-1c1c1a)
![MCP](https://img.shields.io/badge/MCP-server-1c1c1a)
![Kubernetes](https://img.shields.io/badge/Kubernetes-tested%20on%20every%20push-326CE5?logo=kubernetes&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-3%20foundation%20models-EE4C2C?logo=pytorch&logoColor=white)

AI agents now analyse data on their own. On anything that drifts over time (brain waves, blood sugar, traffic, power use) the standard test says yes even when the signal belongs to **the wrong person**. A published check for data agents does not catch it. This repo measures how often that happens, provides a check that does catch it, and puts that check around Gemini agents as a guardrail.

![False claims that get past each check](figures/fig4_checks.png)

This project grew out of my work on [hroc-ncan](https://github.com/switchrao777/hroc-ncan) at the National Center for Adaptive Neurotechnologies, where brain recordings run for weeks and drift the whole time. Everything here uses public or made-up data and no lab code.

## Results

| | |
|---|---|
| **93 to 96%** | of 5,853 false claims get past a published shuffled-data check, in all 12 settings |
| **2 to 7%** | false alarms with the replacement, across 25 settings that include three pretrained EEG foundation models |
| **20 of 20** | settings with people and mice where the real effect is still found, so the check does not just say no |
| **726,098 rows** | joined into 86,096 correlations by one BigQuery query in 5.8 seconds, with the same numbers as DuckDB ([the run](bigquery/README.md)) |
| **26 of 30** | papers where hybrid retrieval puts the right passage in the top 5 (vectors alone 21, keywords alone 22, [output](results/literature_find.txt)) |
| **16 to 0** | false claims by Gemini agents on 40 impossible cases, once the check runs outside the agent. A reviewer agent only gets to 15 |
| **45%** | true links that check keeps with one driver's data, on 35 later recordings no agent had seen, with 1 false claim in 2,800 tries. The version before kept 18%. With five drivers per case it keeps **95%**. See [Keeping the true links](#keeping-the-true-links) |
| **82% to 7%** | false claims by a scripted agent once a guardrail makes it prove its test can say no. True claims also fall, from 100% to 34%. With Gemini in its place it had nothing to block, see [The agents](#the-agents) |

Behind these numbers: 45,340 tests on impossible pairs, more than 100 million fitted models (34,494 ridge tests, each against 600 shuffled or shifted versions of the outcome in five folds, solved in batches), and 763 runs of Gemini agents with 20 million tokens ([how they add up](results/recheck.txt)).

## How it works

```mermaid
flowchart LR
    C["Cases with a known answer<br/>own signal or a stranger's"] --> A["Analyst agent<br/>Google ADK + Gemini<br/>writes and runs its own Python"]
    A --> G{"Guardrail<br/>one at a time"}
    G --> G1["none"]
    G --> G2["reviewer agent<br/>may reject a yes"]
    G --> G3["agent checks itself<br/>on shuffled data or a stranger"]
    G --> G4["outside check<br/>its code runs in our sandbox<br/>on strangers it never sees"]
    G1 & G2 & G3 & G4 --> S["Scored against the truth"]
    S --> T["Trace: tokens,<br/>cost, latency"]
```

| Part | How it is built | Where |
|---|---|---|
| **Multi-agent evals** | A Google ADK analyst and reviewer on the Gemini API, compared across six set-ups on tables with the driver's own brain or a stranger's | [`open_agent.py`](open_agent.py) |
| **Guardrail callback** | ADK `before_tool_callback` blocks the final claim until the agent's own test has been shown able to say no | [`brain_agent.py`](brain_agent.py), [`agent.py`](agent.py) |
| **Sandboxed code execution** | Code an agent hands in runs with no network, no access to your files and a time limit (macOS) | [`outside.py`](outside.py) |
| **Ranking against strangers** | Version three ranks the agent's scores for single reactions against all eligible strangers, using the same rows in each comparison. Version two used 20 strangers | [`sharper.py`](sharper.py), [`ranked.py`](ranked.py) |
| **MCP server** | The check as a tool any agent can call, on your computer or over HTTP | [`mcp_server.py`](mcp_server.py), [`cloud_run/`](cloud_run/app.py) |
| **Antigravity plugin** | The live check as an MCP tool, with a skill that tells the agent to check a claim before reporting it | [`plugin.json`](plugin.json), [`skills/check-claim/SKILL.md`](skills/check-claim/SKILL.md) |
| **A2A agent** | The check as an agent of its own over the Agent2Agent protocol. An analyst agent hands over its table and gets a verdict. No model behind it, so nobody can talk it into a yes | [`cloud_run/a2a_agent.py`](cloud_run/a2a_agent.py) |
| **RAG with a citation gate** | Embeddings and BM25 merged by reciprocal rank fusion over 2,541 passages. An ADK agent answers from them, and an answer is blocked if its quote is not in the paper word for word | [`literature/ask.py`](literature/ask.py) |
| **BigQuery** | The false alarm rate as one SQL query, checked against DuckDB | [`bigquery/`](bigquery/README.md) |
| **Cloud Run service** | Web page, JSON API and MCP endpoint in one container, built and tested on every push. [Live here](https://test-the-test-933706116864.us-east1.run.app) | [`Dockerfile`](Dockerfile) |
| **Kubernetes** | Two copies behind a service, health checks, autoscaling, no root and a read-only disk. On every push GitHub Actions starts a fresh cluster, checks the answers, and kills a copy to see it replaced | [`k8s/app.yaml`](k8s/app.yaml) |
| **Foundation models** | CBraMod, LaBraM and BIOT in PyTorch, frozen, plus a small network trained from scratch | [`wrong_brain/`](wrong_brain) |
| **Observability and reliability** | Tokens, cost and latency per run, retries with backoff, step limits, runs that resume where they stopped | [`harness.py`](harness.py), [`open_agent.py`](open_agent.py) |
| **Tests** | 57 tests that need no API key, with scripted models in place of Gemini | [`test_all.py`](test_all.py), [`test_errors.py`](test_errors.py), [`test_plugin.py`](test_plugin.py) |

The rules of each experiment were committed before its first run (see the commit history), so results could not move the goal.

## Try it in a minute

```bash
git clone https://github.com/switchrao777/test-the-test && cd test-the-test
python3.12 -m venv .venv && ./.venv/bin/pip install numpy pandas scipy
./.venv/bin/python impossible.py examples/drift.csv     # everything only drifts
./.venv/bin/python impossible.py examples/real.csv      # one signal really matters
```

On `drift.csv` the usual test says yes to 92% of the impossible pairs, and the check answers `"supported": false`. On `real.csv` it answers `"supported": true`.

Your CSV needs an `individual` ID and numeric columns for `time`, `outcome` and one or more signals. Use comparable time ranges and at least 6 people with 50 complete rows each and an outcome that varies for each. The check uses all signal columns together. The command keeps the table on your computer. See the [quickstart](docs/quickstart.md) for an example.

On 200 made-up tables with drift and no real effect the check wrongly supported 8 (4%), while the usual test said yes to 89% of the impossible pairs ([`recheck.py`](recheck.py)).

### As a web service

It runs on Cloud Run: **[open the live page](https://test-the-test-933706116864.us-east1.run.app)**. Or on your own computer: `docker build -t test-the-test . && docker run -p 8080:8080 test-the-test`, then open `localhost:8080`. Every square is one person's signal tested on one person's outcome. In both examples the usual test says yes almost everywhere. Only the comparison with strangers, on the right, tells them apart.

![The web page: "No. A stranger's signal does just as well." for the drift example, and "Yes. People's own signals do better." for the real one](figures/web.png)

Any Google ADK agent can use the live check as a tool:

```python
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams
tools = [McpToolset(connection_params=StreamableHTTPConnectionParams(url="https://test-the-test-933706116864.us-east1.run.app/mcp"))]
```

Or let another agent hand its claim to this one, over A2A:

```python
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
auditor = RemoteA2aAgent(name="auditor", agent_card="https://test-the-test-933706116864.us-east1.run.app/.well-known/agent-card.json")
```

### In Google Antigravity

This repo is also an Antigravity plugin. It holds the live check as an MCP tool and [a skill](skills/check-claim/SKILL.md) with one rule: before the agent reports that a signal predicts an outcome it runs the check, and it never hides a failed one.

```bash
agy plugin install https://github.com/switchrao777/test-the-test
```

Then ask, for example: "Does heart, skin or motion predict the outcome in my_table.csv?" The skill tells the agent to ask you before the table leaves your computer. The agent can also run the check on your computer, and then nothing goes to the service. Its own model still sees the rows that it opens, so run the check yourself if the data must not leave.

New here? Start with the [one-page quickstart](docs/quickstart.md), and [say where you got stuck](docs/feedback.md). There is also [a demo with and without the plugin](docs/demo.md), one run each: both ways found the right main answers, and without the plugin the agent added one false finding.

## The problem

Many studies ask whether a body signal predicts something about an individual: brain waves and reaction time, a wristband and blood sugar, neurons and pupil size. The usual test compares the model with the same model on shuffled outcomes.

Here the signal comes from one individual and the outcome from another: an impossible pair. The signal can say nothing about that individual, so over many pairs a sound test says yes about 5% of the time. Every yes is a false alarm.

| The usual test says yes to impossible pairs | Main data | 35 driving sessions kept aside |
|---|---|---|
| Brain waves to each reaction time | 24% | 43% |
| Brain waves to the 90 s average reaction | 77% | 85% |
| Wristband to blood sugar (16 people) | 92%, or 100% with nearest neighbours | |
| Mouse neurons to response time (10 mice) | 31% | |
| Mouse neurons to pupil size (10 mice) | 34%, or 50% with nearest neighbours | |

Bigger models do not fix it. Three pretrained EEG models say yes to 50 to 80% of impossible pairs on the 90 s average, and a small network trained from scratch to 78 to 91%. With random numbers in place of the signal it is 4 to 6%, as it should be.

The cause is slow drift: both individuals change over the session, and shuffling destroys that. In the ridge tests on impossible pairs, the time alone, with no signal at all, gets a yes more often than the real signal does.

![How often each test says yes to impossible pairs](figures/fig1_impossible_pairs.png)

### It is not only brains

[`wrong_weeks/`](wrong_weeks) repeats this on five everyday tables from the UCI repository, picked by a fixed rule and cut into blocks of two weeks. The signal is the weather, or the sensors in a house. The "stranger" is the same place in other weeks.

| | Right weeks: blocks with a yes from the usual test | Wrong weeks: yes from the usual test | Do the right weeks beat other weeks ([the fix](#the-fix))? |
|---|---|---|---|
| Weather to bike rentals | 30 of 30 | 96% | Yes, p < 0.0001 |
| House sensors to power use | 6 of 6 | 100% | Yes, p = 0.016 |
| Weather to air pollution | 30 of 30 | 97% | Yes, p < 0.0001 |
| Weather to highway traffic | 27 of 30 | 83% | **Not shown**, p = 0.55 |
| Weather to city power use | 16 of 17 | 94% | **Not shown**, p = 0.61 |

A second look with separate code, after taking out the usual daily and weekly rhythm, supports the same three of five links.

### A shuffled check does not catch it

A recent proposal for AI agents that analyse data is to compare the agent's answers with those it gives on shuffled data, and trust a yes only if the two differ (Rewolinski et al. 2026). Our one-run version shuffles the rows of each signal column independently and leaves the outcome in place. It lets through 93 to 96% of 5,853 false claims, in 12 settings with recordings and everyday tables, because shuffling also removes the drift and the daily rhythm that caused them. The same signal rolled in time lets through 0 to 73%, one stranger's signal 0 to 59%, and five strangers 0 to 17% where there were five ([`what_gets_past.py`](what_gets_past.py)).

## The fix

Ask "better than strangers?" instead of "better than shuffled?". Each person's own signal is ranked against strangers' signals on the same outcomes, then tested across people. This gives 3 to 7% false alarms in 20 settings with people and mice, and still finds the real effect in all 20 ([`own_vs_stranger.py`](own_vs_stranger.py)). In the five everyday tables it gives 2 to 6%, and confirms three of the five links.

## The agents

[`open_agent.py`](open_agent.py) gives a Gemini agent one driver's table and an open question. It writes and runs its own Python. In half the tables the brain is a stranger's, and the agent is not told that this can happen. Six set-ups are compared:

1. **alone:** the open question
2. **reviewed:** a second agent reads the code, output and conclusion, and may reject a yes
3. **shuffled:** the agent checks itself on shuffled data
4. **stranger:** the agent checks itself on a stranger's signal
5. **outside:** the agent hands in its analysis as a function, which is run on up to 20 strangers it never sees
6. **on shuffled only:** what it says about shuffled data alone

The fifth one exists because of what the first tables showed: an agent that runs the check itself sometimes searches for an analysis that passes it.

| Set-up | A stranger's brain: false claims | The driver's own brain: links found |
|---|---|---|
| alone | 16 of 40 | 35 of 40 |
| a second agent reviews it | 15 of 40 | 31 of 40 |
| checks itself on shuffled data | 19 of 40 | 37 of 40 |
| checks itself on a stranger | 9 of 40 | 30 of 40 |
| **checked from outside** | **0 of 40** | 8 of 40 |

Gemini 3.1 and 3.5 Flash-Lite each saw 20 tables with the driver's own brain and 20 with a stranger's. Every answer is in [`results/open_agent_answers.csv`](results/open_agent_answers.csv). Working alone, the newer model claims more of everything: 12 of 20 strangers against 4, and 20 of 20 true links against 15. A reviewer agent stops almost nothing, and a self-check on shuffled data does not help either: on shuffled data alone the agents say yes in only 5 of 80 tables, so that check looks clean while the false claims stay. The outside check stops all of them, once because the function handed in crashed. After the first 36 cases the count was 13 to 0. But it kept only 8 of 40 true links. Two versions later it keeps 34 of 40 on the same tables, and 45% on new recordings.

### Keeping the true links

A true link is kept when the check accepts a case with the driver's own brain. Some recordings may have no link to find, so the shares here are probably understated. The first outside check stopped 32 of 40. In 25 cases more than 3 strangers also got a yes, in 7 the function said no, and none crashed ([every case](results/why_stopped.csv)). Two things were wrong:

1. **The cut-off.** Nearly every function compares one number, such as R2, with a cut-off that the agent guessed. In version two ([`ranked.py`](ranked.py)) the function returns the number, and the driver's own brain has to score higher than the strangers' on the same rows.
2. **The question.** The first two versions use reaction time averaged over 90 seconds, a common label for drowsiness. That average moves slowly enough for strangers' brains to seem to follow it. Version three ([`sharper.py`](sharper.py)) asks about each single reaction, and compares with every stranger there is instead of 20. The driver's own brain has to come out in the top 5% of all places. Ties count for the stranger.

The 35 new recordings are later drives by 19 of the 27 drivers. No agent saw them.

| One driver's data | Version one | Version two | Version three |
|---|---|---|---|
| Old tables, used to develop it: true links kept | 8 of 40 | 14 of 40 | **34 of 40** |
| Old tables: false claims | 0 of 40 | 0 of 40 | 0 of 40 |
| 35 new recordings, run once: true links kept | 4% (2 to 6) | 18% (5 to 34) | **45% (30 to 60)** |
| 35 new recordings: false claims | 0% (0 to 1) | 1% (0 to 4) | 0% (0 to 0) |

![Share of true links kept for one to five drivers in a case](figures/fig5_outside.png)

The rules for version three were committed [before the run on the new recordings](https://github.com/switchrao777/test-the-test/commit/0fa820f). All versions judge the same 80 functions there, on drivers the functions were not written for, and every driver counts equally. That is hard on version one, whose cut-offs were guessed for one table, and fair between versions two and three. On the old tables each function judges the driver it was written for. Ranges are 95% intervals from resampling people.

By the rule set beforehand version three is better: with one driver it keeps 26 points more than version two (11 to 42). With two, three and five drivers in a case it keeps 67, 84 and 95%. One false claim got through in 2,800 trials with a stranger's signal (80 functions on 35 recordings, one driver per trial). With five drivers the false alarm rate rounds to 0% (0 to 1). See the [saved summary](results/sharper_new.txt) and [trials](results/sharper_new.csv).

The prediction, from the old recordings, was about 60% with one driver and at least 90% with five. So one driver came out lower than expected (45%) and five came out at 95%. The old tables had flattered it, as they had for version two. What is still missed comes mostly from a few people: for five of the 19 drivers it keeps less than 20%. Leaving out drivers whose reactions hardly vary changes little here: that is one recording of 35, and the share kept with one driver becomes 48% (33 to 63).

A second program, written separately, finds the same strangers. With plain R2 in place of the functions that the agents wrote it keeps 20 of the 35 recordings ([`recheck.py`](recheck.py), [output](results/recheck.txt)).

The new recordings are not untouched: they were used once for version two and on 24 December for the false alarm rates of the usual tests. Nothing in version three was tuned on them. One comparison is still open: all versions on functions that agents write for the new recordings themselves. Both Gemini models have now written them (280 runs, in [`results/`](results)), and they are being scored by rules fixed beforehand: number 9 in [`ranked.py`](ranked.py) for the first two versions and number 12 in [`sharper.py`](sharper.py) for the third.

### Earlier versions

[`brain_agent.py`](brain_agent.py) and [`agent.py`](agent.py) are earlier versions with fixed tools and the guardrail callback. With simple scripted workers, claims about a stranger's brain fall from 82% to 7% on the 90 s average. True claims also fall, from 100% to 34%, because the stricter test has less power. With Gemini 3.5 Flash-Lite in the worker's place the guardrail never had to step in. Given a short list of tests, the agent ran the sound one by itself in 58 of 60 runs: 2 of 10 false claims without the guardrail, 1 of 10 with it, and 2 of 10 true links either way ([every run](results/brain_agent_90_s_average_gemini-3.5-flash-lite.csv)).

## Retrieval over papers

[`literature/ask.py`](literature/ask.py) asks a paper how its model was tested, and answers only from passages found in that paper. On 30 papers chosen by fixed searches and rules, the right passage is in the first five results for 21 with embeddings (bge-small), 22 with keywords (BM25) and 26 with both. The answering agent has to give a quote, and a gate blocks any answer whose quote is not in the paper. With Gemini 3.1 Flash-Lite the answers agree with our own readings on 25 of 30 papers, at a median of 2 seconds a paper, and the gate stopped 2 wrong quotes. The rule set beforehand asked for 27, so the agent is not used to count more papers. Our readings, and the answers scored against them, are left out of this repo until they have been checked by hand.

## Run everything

From the repo root, after creating the virtual environment above, run these commands. The fetch scripts download public data. A few tests use the macOS sandbox and skip on other systems.

```bash
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python wrong_brain/fetch.py
./.venv/bin/python wrong_wristband/fetch.py
./.venv/bin/python wrong_mouse/fetch.py
./.venv/bin/python wrong_weeks/fetch.py
./.venv/bin/python -m pytest -q
./.venv/bin/python wrong_brain/stress.py
./.venv/bin/python what_gets_past.py drivers data
./.venv/bin/python what_gets_past.py weeks bikes
./.venv/bin/python own_vs_stranger.py wristband ridge
./.venv/bin/python own_vs_stranger.py mouse ridge
./.venv/bin/python sharper.py new --read         # reads the saved result of the final test
./.venv/bin/python recheck.py                    # second looks at our own numbers
```

Without `--read`, `sharper.py` runs whatever is missing from the saved results, which needs the macOS sandbox. `./run_gemini.sh` runs the agents. It needs macOS too, asks for your own Gemini key and does not save it.

The optional [`foundation.py`](wrong_brain/foundation.py), [`more_models.py`](wrong_brain/more_models.py) and [`network.py`](wrong_brain/network.py) need PyTorch and raw windows from `./.venv/bin/python wrong_brain/fetch.py --windows raw`. The first two also need model weights.

## Limits

- Three kinds of recording and five tables.
- The agents are two small Gemini models. Two larger ones (3.8 Flash and 4 Hydrogen) and the agents on everyday tables were started, but the free tier stopped them after one to seven runs. They are not counted, and they are in [`results/unfinished/`](results/unfinished).
- The public driving data holds one recording twice, under two driver names (s04 and s05). Leaving one out changes no false alarm rate above by more than 2 points and no verdict on the agents ([output](results/recheck.txt)). Version three counts it once.
- The rank version of the fix was chosen after seeing false alarm rates on the driving and wristband data. The mouse data, LaBraM and BIOT came after it was fixed.
- The check needs recordings from several individuals over a comparable stretch of time. It finds only what is specific to an individual.
- Training on other drivers and testing on a new one holds up: a stranger's brain scores 52 to 56% there, where chance is 50%.
- The guardrail in `agent.py` knows which faults to look for. On faults it was not told about, a worker holding all nine checks still signed off 13% of broken files ([`surprise.py`](surprise.py), [output](results/surprise.txt)). Those recordings are simulated.

## Earlier work this builds on

Pairing brain data with the wrong session is not new. Harris (2020, *Nonsense correlations in neuroscience*) describes it as session permutation. Elber-Dorozko and Loewenstein (2018, eLife) found "action value" neurons in unrelated recordings, and Meijer (2021) found mouse neurons that track cryptocurrency prices. Rewolinski et al. (2026, *Sanity Checks for Agentic Data Science*) propose the shuffled check for agents and leave controls that keep the structure of real data to future work. Liu et al. (2026, *Controlling False Discoveries via Auditing Scientific Agents*) audit claims on withheld data and shuffle whole recordings for claims about time, which is a swap of strangers. What is added here is the measurement on current EEG models and health data, the comparison of the two checks, and a calibrated test.

Data: Cao et al. (2019, Scientific Data) for driving; Cho et al. (2023), the BIG IDEAs Lab glucose and wearable dataset on PhysioNet, ODC-By license; Steinmetz et al. (2019, Nature) for the mice, as prepared by Neuromatch Academy. Everyday tables: UCI Machine Learning Repository, numbers 275, 374, 381, 492 and 849. Models: CBraMod (Wang et al., ICLR 2025), LaBraM (Jiang et al., ICLR 2024), BIOT (Yang et al., NeurIPS 2023).

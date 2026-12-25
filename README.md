# Test the test

Ask your analysis a question whose answer must be no. If it says yes, the analysis is broken, not the world.

![How often each test says yes to impossible pairs](figures/fig1_impossible_pairs.png)

## The problem

Many studies ask whether a body signal predicts something about an individual: brain waves and reaction time, a wristband and blood sugar, neurons and pupil size. The usual test compares the model with the same model on shuffled outcomes.

Here the signal comes from one individual and the outcome from another. The signal can say nothing about that individual, so a sound test should say yes about 5% of the time.

| The usual test says yes to impossible pairs | Main data | 35 driving sessions kept aside |
|---|---|---|
| Brain waves to each reaction time | 24% | 43% |
| Brain waves to the 90 s average reaction | 77% | 85% |
| Wristband to blood sugar (16 people) | 92%, or 100% with nearest neighbours | |
| Mouse neurons to response time (10 mice) | 31% | |
| Mouse neurons to pupil size (10 mice) | 34%, or 50% with nearest neighbours | |

Bigger models do not fix it. Three pretrained EEG models (CBraMod, LaBraM, BIOT) say yes to 50 to 80% of impossible pairs on the 90 s average, and a small network trained from scratch to 78 to 91%. Random numbers in place of the signal give 4 to 6%, so the code is sound.

The cause is slow drift: both individuals change over the session, and shuffling destroys that. The time alone, with no signal at all, gets a yes more often than the real signal does.

## It is not only brains

`wrong_weeks/` repeats this on five everyday tables from the UCI repository, picked by a fixed rule. The signal is the weather, or the sensors in a house. The "stranger" is the same place in other weeks.

| | Usual test says yes, right weeks | Usual test says yes, wrong weeks | Do the right weeks beat other weeks? |
|---|---|---|---|
| Weather to bike rentals | 30 of 30 | 96% | Yes, p < 0.0001 |
| House sensors to power use | 6 of 6 | 100% | Yes, p = 0.016 |
| Weather to air pollution | 30 of 30 | 97% | Yes, p < 0.0001 |
| Weather to highway traffic | 27 of 30 | 83% | **No**, p = 0.55 |
| Weather to city power use | 16 of 17 | 94% | **No**, p = 0.61 |

A second look with separate code, after taking out the usual daily and weekly rhythm, gives the same answers (`wrong_weeks/second_look.py`).

## A shuffled check does not catch it

A recent proposal for AI agents that analyse data is to compare the agent's answers with those it gives on shuffled data, and trust a yes only if the two differ (Rewolinski et al. 2026). On these recordings a one-run version of that check lets through 93 to 96% of 5,853 false claims, in all 12 settings, because shuffling also removes the drift and the daily rhythm that caused them. The same signal rolled in time lets through 0 to 73%, so even a single recording allows a far better check. One stranger's signal lets through 0 to 59%, less than a shift in 10 of the 12, and five strangers 0 to 17% (`what_gets_past.py`).

![What gets past each check](figures/fig4_checks.png)

## The fix

Ask "better than strangers?" instead of "better than shuffled?". Each person's own signal is ranked against strangers' signals on the same outcomes, then tested across people. This gives 3 to 7% false alarms in 20 settings with people and mice, and still finds the real effect in all 20 (`own_vs_stranger.py`). In the everyday tables it gives 2 to 6%, and confirms three of the five links.

## Use it on your own data

A table with the columns `individual`, `time`, `outcome` and one or more signals is enough:

```bash
python impossible.py my_table.csv
```

It reports how often the usual test is fooled on your data, and whether people's own signals beat strangers'. On 200 made-up tables with drift and no real effect it wrongly supported 8 (4%), while the usual test said yes to 89% of the impossible pairs. AI agents can call the same check through `mcp_server.py` (Model Context Protocol). The table stays on your computer.

## AI agents

`open_agent.py` gives a Gemini agent (Google ADK) one driver's table and an open question. It writes and runs its own Python. In half the tables the brain is a stranger's. Five set-ups are compared: alone, reviewed by a second agent, checking itself on shuffled data, checking itself on a stranger, and looking at shuffled data only. These runs are not finished.

`brain_agent.py` and `agent.py` are earlier versions with fixed tools, where a `before_tool_callback` blocks the final claim until the agent's own test has been shown able to say no. With simple scripted workers, claims about a stranger's brain fall from 82% to 7% on the 90 s average. True claims also fall, from 100% to 34%, because the stricter test has less power.

## How recent papers test

`literature/` holds 30 papers chosen by fixed searches and rules. 16 test only on individuals the model never saw. 14 test, at least once, on individuals it was trained on. None compares the signal with another individual's, or with a model that knows only the time. The readings still have to be checked by hand (`literature/table.csv`).

`literature/ask.py` is a small retrieval system that will count more papers. On these 30, the right passage is in the first five results for 21 papers with embeddings, 22 with keywords and 26 with both. An agent answers from the passages it finds, and a gate blocks any answer whose quote is not in the paper.

## When the usual setup is fine

Training on other drivers and testing on a new one holds up. The right brain scores 71% on alert or drowsy, and a stranger's brain 52 to 56%, where chance is 50%. But a clock with no brain data scores 58 to 68%, and the brain does not reliably beat it (`results/new_driver_*.txt`).

## Run it

```bash
python3.12 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python wrong_brain/fetch.py
./.venv/bin/python wrong_wristband/fetch.py
./.venv/bin/python wrong_mouse/fetch.py
./.venv/bin/python wrong_weeks/fetch.py
./.venv/bin/python -m pytest -q
./.venv/bin/python wrong_brain/stress.py
./.venv/bin/python wrong_wristband/wrong_wristband.py
./.venv/bin/python wrong_mouse/wrong_mouse.py
./.venv/bin/python what_gets_past.py drivers data
./.venv/bin/python what_gets_past.py weeks traffic
./.venv/bin/python own_vs_stranger.py mouse ridge
./.venv/bin/python own_vs_stranger.py weeks traffic
```

`run_gemini.sh` runs the agents on Gemini and asks for your key. `foundation.py`, `more_models.py` and `network.py` also need PyTorch. `bigquery/` holds the same idea as one SQL query.

## What this does not show yet

- Three kinds of recording and five tables. The driving study's later sessions come from 19 of the same 27 drivers.
- The rank version of the fix was chosen after seeing false alarm rates on the driving and wristband data. The mouse data, LaBraM and BIOT came after it was fixed.
- The check needs recordings from several individuals over a comparable stretch of time. It finds only what is specific to an individual.
- The gate knows which faults to look for. On faults it was not told about, a worker holding all nine checks still signed off 13% of broken files (`surprise.py`).
- The recordings in `agent.py` are simulated.

## Earlier work this builds on

Pairing brain data with the wrong session is not new. Harris (2020, *Nonsense correlations in neuroscience*) describes it as session permutation. Elber-Dorozko and Loewenstein (2018, eLife) found "action value" neurons in unrelated recordings, and Meijer (2021) found mouse neurons that track cryptocurrency prices. Rewolinski et al. (2026, *Sanity Checks for Agentic Data Science*) propose the shuffled check for agents and leave controls that keep the structure of real data to future work. Liu et al. (2026, *Controlling False Discoveries via Auditing Scientific Agents*) audit claims on withheld data and shuffle whole recordings for claims about time, which is a swap of strangers. What is added here is the measurement on current EEG models and health data, the comparison of the two checks, and a calibrated test.

Data: Cao et al. (2019, Scientific Data) for driving; Cho et al. (2023), the BIG IDEAs Lab glucose and wearable dataset on PhysioNet, ODC-By license; Steinmetz et al. (2019, Nature) for the mice, as prepared by Neuromatch Academy. Everyday tables: UCI Machine Learning Repository, numbers 275, 374, 381, 492 and 849. Models: CBraMod (Wang et al., ICLR 2025), LaBraM (Jiang et al., ICLR 2024), BIOT (Yang et al., NeurIPS 2023).

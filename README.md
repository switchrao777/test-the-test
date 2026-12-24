# Test the test

Ask your analysis a question whose answer must be no. If it says yes, the analysis is broken, not the world.

![How often each test says yes to impossible pairs](figures/fig1_impossible_pairs.png)

## The problem

Many studies ask whether a body signal predicts something about an individual: brain waves and reaction time, a wristband and blood sugar, neurons and pupil size. The usual test compares the model with the same model on shuffled outcomes.

Here the signal comes from one individual and the outcome from another. Nothing real can be there, so a sound test should say yes about 5% of the time.

| The usual test says yes to impossible pairs | Main data | 35 driving sessions kept aside |
|---|---|---|
| Brain waves to each reaction time | 24% | 43% |
| Brain waves to the 90 s average reaction | 77% | 85% |
| Wristband to blood sugar (16 people) | 92%, or 100% with nearest neighbours | |
| Mouse neurons to response time (10 mice) | 31% | |
| Mouse neurons to pupil size (10 mice) | 34%, or 50% with nearest neighbours | |

It is not one weak model. A pretrained EEG model (CBraMod) says yes to 50 to 58% of impossible pairs on the 90 s average, and a small network trained from scratch to 78 to 91%. Random numbers in place of the signal give 4 to 6%, so the code is sound.

The cause is slow drift: both individuals change over the session, and shuffling destroys that. In simulation, unrelated signals with no drift give 2% false alarms. If each value remembers three samples back it is 87%, and at ten samples 100% (`drift.py`).

![False alarms against drift](figures/fig3_drift_simulation.png)

## The fix

Ask "better than strangers?" instead of "better than shuffled?". Each person's own signal is ranked against strangers' signals on the same outcomes, then tested across people. This gives 3 to 7% false alarms in twelve settings, and still finds the real effect in all twelve. The last two, in mice, were run once, after the rule was fixed and committed (`git log`).

## When the usual setup is fine

Training on other drivers and testing on a new one holds up. The right brain scores 71% on alert or drowsy, and a stranger's brain 52 to 56%, where chance is 50%. But a clock with no brain data scores 58 to 68%, and the brain does not reliably beat it (`results/new_driver_*.txt`).

## An agent that has to test its own test

AI agents now run this kind of analysis by themselves. Two small Google ADK agents here work under a gate: a `before_tool_callback` that blocks the final claim until the agent's own test has been shown able to say no.

- `brain_agent.py` decides whether brain activity predicts reactions. In half its cases the brain is a stranger's.
- `agent.py` works out the file format of an old recording whose manual may be wrong. Its checks count only if they fail on a copy broken on purpose.

Three set-ups are compared (`harness.py`): plain, able to test its own test, and gated. So far only simple scripted workers have run. With the gate, claims about a stranger's brain fall from 82% to 7% on the 90 s average. True claims also fall, from 100% to 34%, because the stricter test has less power.

## Run it

```bash
python3.12 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/python wrong_brain/fetch.py
./.venv/bin/python wrong_wristband/fetch.py
./.venv/bin/python wrong_mouse/fetch.py
./.venv/bin/python -m pytest -q
./.venv/bin/python wrong_brain/stress.py
./.venv/bin/python wrong_wristband/wrong_wristband.py
./.venv/bin/python wrong_mouse/wrong_mouse.py
./.venv/bin/python own_vs_stranger.py mouse ridge
```

`run_gemini.sh` runs both agents on Gemini and asks for your key. `foundation.py` and `network.py` also need PyTorch.

## What this does not show yet

- No language model has been run on the agents.
- Three datasets. The driving study's later sessions come from 19 of the same 27 drivers.
- The rank version of the fix was chosen after seeing false alarm rates on the driving and wristband data. Only the mouse data are an independent check of it.
- The gate knows which faults to look for. On faults it was not told about, a worker holding all nine checks still signed off 13% of broken files (`surprise.py`).
- The recordings in `agent.py` are simulated.

## Earlier work this builds on

Pairing brain data with the wrong session is not new. Harris (2020, *Nonsense correlations in neuroscience*) describes it as session permutation. Elber-Dorozko and Loewenstein (2018, eLife) found "action value" neurons in unrelated recordings, and Meijer (2021) found mouse neurons that track cryptocurrency prices. What is added here is the measurement on current EEG models and health data, and the gate for agents.

Data: Cao et al. (2019, Scientific Data) for driving; Cho et al. (2023), the BIG IDEAs Lab glucose and wearable dataset on PhysioNet, ODC-By license; Steinmetz et al. (2019, Nature) for the mice, as prepared by Neuromatch Academy. Model: CBraMod (Wang et al., ICLR 2025).

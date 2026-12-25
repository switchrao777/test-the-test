# The check on BigQuery

`impossible_pairs.sql` joins every signal with everybody's outcomes at the same time into the recording, and counts how often a plain correlation test calls the pair significant. For two different people every finding is a false alarm, so a sound test would sit near 5%.

It ran on BigQuery on 24 December 2026: 726,098 rows, 86,096 correlations, 47.6 MB processed, 5.8 seconds. The result is in `ran_on_bigquery.csv`, and it equals the DuckDB result in `expected.csv` row for row.

| Recording | Outcome | False alarms, other people | Yes to people's own signal |
|---|---|---|---|
| Driving, brain waves | 90 s average reaction | 28.4% | 54.1% |
| Driving, brain waves | each reaction | 14.5% | 45.9% |
| Mice, neurons | pupil size | 15.9% | 31.9% |
| Mice, neurons | response time | 11.3% | 19.6% |
| Wristband | blood sugar | 63.6% | 79.2% |

These are single correlations, one signal at a time. The models in the main README combine all signals, so their numbers are higher.

## Run it

```bash
python bigquery/events.py          # makes events.csv from the public data (run the fetch.py scripts first)
python bigquery/try_here.py        # the same query on your computer, with DuckDB
```

Then load `events.csv` as the table `impossible_pairs.events` in your own project and run `impossible_pairs.sql`. The free sandbox is enough.

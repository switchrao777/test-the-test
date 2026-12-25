# Test the Test quickstart

Test the Test checks whether someone's own measurements predict their outcome better than measurements from other people do.
For example, it can check whether a person's heart rate helps predict their fatigue score, even when everyone's heart rate and fatigue both rise during the day.

## Prepare your CSV

Use `individual` for a person ID, `time` for a number such as minutes since the start, and `outcome` for the number you want to predict.
Add one or more numeric signal columns, such as `heart`. Use the same time unit for everyone.
All signal columns are tested together. To ask about a single signal, keep only that one.
You need at least 6 people with 50 complete rows each and an outcome that changes for each of them.

```csv
individual,time,outcome,heart
p01,0,3,72
p01,10,4,78
p02,0,2,69
```

Save as CSV UTF-8 with commas. The live service accepts up to 2 MB, 20,000 rows, 40 people and 16 signals.

## Run the check

1. Open the [live page](https://test-the-test-933706116864.us-east1.run.app) and drop your CSV onto **Your own CSV**. You can also click to choose it.
2. With Google Antigravity, run `agy plugin install https://github.com/switchrao777/test-the-test` in a terminal.
   Then ask the agent “Does heart, skin or motion predict the outcome in my_table.csv?” It should ask you before it sends the table.
3. For private data, run these commands on your own computer. For the last command, replace the example path with the path to your CSV.

```bash
git clone https://github.com/switchrao777/test-the-test && cd test-the-test
python3.12 -m venv .venv && ./.venv/bin/pip install numpy pandas scipy
./.venv/bin/python impossible.py examples/drift.csv
```

Ways 1 and 2 send your table to our server on Google Cloud. The server reads it in memory and does not keep it.
Way 3 keeps your table on your computer.
An Antigravity agent can also run the check on your computer. But its model sees every row that the agent opens. The plugin tells it not to open private tables, and in three tests it opened the first rows each time. For data that must not leave, use way 3 yourself.

## Read the answer

- **Not supported** in `drift.csv`. Own signals beat strangers' signals for 6 of 12 people (p = 0.56396).
  The usual test said yes to 91.7% of pairs made from different people.
- **Supported** in `real.csv`. Own signals beat strangers' signals for 12 of 12 people (p = 0.00024).
  The usual test said yes to 93.9% of pairs made from different people.

“Not supported” means this table does not show more than a stranger's signal would. A link may still exist.

## When to use something else

Skip this check if you have fewer than 6 people or only one measurement per person.
Use a different method to compare groups or to establish cause. Do not use this check to make medical or safety decisions.
If you cannot send the data to a server, use way 3.

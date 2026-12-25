---
name: check-claim
description: >-
  Checks whether a signal really predicts an outcome within individuals, by comparing each individual's signal with strangers' signals.
  Use before reporting, writing down or building on any claim that a signal, sensor, feature or metric predicts, tracks or correlates
  with an outcome that was measured many times in several people, animals, machines or places, and when the user asks whether such a
  claim holds. Don't use for one measurement per individual, for comparing groups, or for proving a cause.
---

# Check a claim before you report it

**Is the data private?** Then do not open the table, not even its first lines, with any tool. Everything you read goes to the model that
you run on. Get the header with `head -n 1`, then go straight to "On this computer" in step 3. The check reads the rest, and its error
messages say what is wrong with a table.

Two things that both drift over time seem to predict each other, even when they come from two different people. The usual tests miss
this. The check pairs each individual's signal with other individuals' outcomes, where a yes must be false, and then asks whether
the individual's own signal does better.

## The rule

Before you tell the user that a signal predicts an outcome, run this check on the table behind the claim. Write your answer from the
result:

| Result | What you write |
|---|---|
| `"supported": true` | The claim, with `own_beats_strangers` and `p_value`. |
| `"supported": false` | First, in plain words, that the data does not support the claim. For example: "This table does not show that sleep predicts mood. A stranger's sleep does about as well." |
| `"error"`, or no answer | That the claim is unchecked, and why. |

- Never hide, soften or postpone a failed check, also when another test said yes. Report both.
- Never change rows, columns or the gap until the check passes. If you ran it more than once, report every run.
- "Not supported" does not mean that there is no link. It means that this table does not show one.
- "Supported" is about the individuals in this table. It does not prove a cause.

## 1. Ask where the check may run

The live service is not on this computer. Before you send a table, tell the user and wait for the answer, unless they already said
where it may go:

> Before I report this, I want to check it. I can send the table (my_table.csv, 2,400 rows) to the Test the Test service on Google
> Cloud, which reads it in memory and does not keep it. If the data is private, I can run the same check on this computer, and
> nothing is sent. Which one do you want?

Recommend this computer if the table is about health, customers or employees, or has names in it. If nobody can answer, use this
computer. If sending is refused, do not look for another way to send it.

## 2. Prepare the table

A CSV file with commas between the columns:

    individual,time,outcome,sleep,steps
    anna,0,6,7.5,8200
    anna,1,5,6.1,4100

- `individual`: who or what the row belongs to. At least 6 of them, with 50 complete rows each.
- `time`: a number, such as seconds or days since the start. Not a date.
- `outcome`: the number that the signals should predict.
- Every other column counts as a signal, so leave out row numbers and notes. All signals are tested together. To ask about a single
  signal, keep only that one. If you try several one by one, say how many you tried, because one useless signal in twenty passes by
  luck.

If columns have to be renamed or dropped, write a new file, leave the original alone, and tell the user.

## 3. Run it

With the live service, after the user agreed. It takes up to 2 MB, 20,000 rows, 40 individuals and 16 signals. The command needs the
network, so a sandbox without one stops it:

    curl -sS --data-binary @my_table.csv https://test-the-test-933706116864.us-east1.run.app/check

The MCP tool `check_claim` does the same with the table as text. Use it only if you cannot run commands, and only with the complete
table. Never type out a long table or send a part of it, because that changes the data.

On this computer, for private data. The check is `impossible.py` in the top folder of this plugin, two folders above this file. If it
is not there, get it with `git clone --depth 1 https://github.com/switchrao777/test-the-test`. It needs Python 3.10 or newer:

    python3 -m venv ~/.cache/test-the-test
    ~/.cache/test-the-test/bin/pip install numpy pandas scipy
    ~/.cache/test-the-test/bin/python impossible.py my_table.csv

This downloads software and sends no data.

## 4. Answer

Write for somebody who does not know statistics.

1. Yes, no or unchecked, in one plain sentence.
2. The numbers behind it: `own_beats_strangers` and `p_value`. If you ran several checks, give the one that answers the question and say
   how many you ran. Leave the other numbers out unless the user asks.
3. Where the check ran.

For example: "No. This table does not show that sleep predicts mood: a stranger's sleep does about as well (the own signal won for 9 of
21 people, p = 0.41). I ran one check, on the live service."

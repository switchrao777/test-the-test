"""Impossible pairs for any table: can this signal really tell something about an individual?

    python impossible.py my_table.csv                     # columns: individual, time, outcome, and one or more signals
    python impossible.py my_table.csv --gap 30            # match time points at most this far apart

Each individual's signal is also paired with everybody else's outcomes, where a yes is a false alarm.
Three numbers come back:
  1. how often the usual test (random folds, better than shuffled) says yes to those impossible pairs,
  2. how often it says yes to people's own signals,
  3. whether people's own signals beat strangers' signals (rank test over individuals, own_vs_stranger.py).
Only the third one supports a claim, and only the first one says whether the usual test could.
"""
import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent / "wrong_brain"))
import wrong_driver as w  # noqa: E402

LEAST_POINTS, LEAST_PEOPLE = 50, 6
ALIASES = {"individual": ("subject", "participant", "person", "patient", "user", "id", "subject_id", "participant_id", "person_id", "patient_id", "user_id"),
           "time": ("timestamp", "datetime", "date", "day", "hour", "minutes", "seconds", "t"), "outcome": ("y", "target", "label", "score")}


def listed(items):
    items = list(items)
    return ", ".join(items[:5]) + (f" and {len(items) - 5} more" if len(items) > 5 else "")


def label(value, limit=40):
    value = repr(str(value))
    return value if len(value) <= limit else value[:limit - 4] + "..." + value[0]


def read_csv(source):
    """Read CSV from a path or bytes, with a plain error for unreadable input."""
    data = source if isinstance(source, bytes) else Path(source).read_bytes()
    if data.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
        try:
            with ZipFile(io.BytesIO(data)) as archive:
                excel = "xl/workbook.xml" in archive.namelist() or "xl/workbook.bin" in archive.namelist()
        except BadZipFile:
            excel = False
        kind, fix = ("an Excel file", "Open the sheet and save it as CSV UTF-8.") if excel else ("a zip file", "Unzip it and send the CSV inside.")
    elif data.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        kind, fix = "an old Excel or Office file", "Open it and save the sheet as CSV UTF-8."
    elif data.lstrip().startswith(b"%PDF-"):
        kind, fix = "a PDF", "Export the table from the PDF into a spreadsheet and save it as CSV UTF-8."
    elif data.startswith((b"PAR1", b"PARE")) and data.endswith(data[:4]):
        kind, fix = "a Parquet file", "Open the table in a tool that reads Parquet and export it as CSV."
    elif data.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"II*\x00", b"MM\x00*")) or (
            data.startswith(b"RIFF") and data[8:12] == b"WEBP"):
        kind, fix = "an image", "Put the measurements in a spreadsheet and save it as CSV UTF-8."
    else:
        kind = None
    if kind:
        raise ValueError(f"This is {kind}, not a CSV. {fix}")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("This file is not UTF-8. Open it in your spreadsheet and save or download it as CSV UTF-8.") from None
    if not text.strip():
        raise ValueError("The file is empty. Add a header and data rows, then save it as CSV UTF-8.")
    if text.lstrip().startswith(("{", "[")):
        try:
            json.loads(text)
        except (ValueError, RecursionError):
            pass
        else:
            raise ValueError("This is a JSON file, not a CSV. Import its table into a spreadsheet and export it as CSV UTF-8.")
    try:
        header = next(line for line in io.StringIO(text, newline="") if line.strip())
        if (";" in header or "\t" in header) and len(next(csv.reader([header]))) == 1 and any(
                len(next(csv.reader([header], delimiter=d))) > 1 for d in (";", "\t")):
            raise ValueError("This file separates columns with semicolons or tabs. Export it as a CSV with commas between columns.")
        table = pd.read_csv(io.StringIO(text)).replace([np.inf, -np.inf], np.nan)
    except (csv.Error, pd.errors.ParserError):
        raise ValueError("The CSV could not be read. Export it again with commas and the same columns on every row.") from None
    if table.empty:
        raise ValueError("The CSV has a header and no data rows. Add the measurements below the header and save it again.")
    if re.search(r"(?m)^[ \t\r]*\n", text):
        records = csv.reader(io.StringIO(text, newline=""))
        try:
            next((row for row in records if len(row) > 1 or any(cell.strip() for cell in row)), None)
            rows = [i for i, row in enumerate(records, 2) if len(row) > 1 or any(cell.strip() for cell in row)]
        except csv.Error:
            rows = []
        if len(rows) == len(table):
            table.attrs["csv_rows"] = rows
    return table


def check(table, gap=None, draws=200, seed=0, pairs=False):
    """table: a data frame with the columns individual, time, outcome and at least one signal.
    pairs: also return every single pair, for a picture. Rows are outcomes, columns are signals."""
    signals = [c for c in table.columns if c not in ALIASES]
    if missing := [c for c in ALIASES if c not in table.columns]:
        fixes = []
        for name in missing:
            alias = next((c for c in table.columns if str(c).strip().lower() in (name, *ALIASES[name])), None)
            fixes.append(f"Rename {label(alias)} to {name}." if alias is not None else f"Add the {name} column.")
        raise ValueError(f"Missing {', '.join(missing)}. Found {listed(map(label, table.columns))}. {' '.join(fixes)}")
    if nameless := [i for i, c in enumerate(table.columns, 1) if str(c).startswith("Unnamed: ")]:
        raise ValueError(f"Column {nameless[0]} has no name. Remove it if it holds row numbers, because every other column is tested as a signal. "
                         "Otherwise give it a name.")
    if not signals:
        raise ValueError("Add a fourth column with the signal you want to test, such as heart rate.")
    table = table.copy(deep=False)
    for column in ["time", "outcome", *signals]:
        values = table[column]
        if pd.api.types.is_numeric_dtype(values):
            continue
        numbers = pd.to_numeric(values, errors="coerce")
        if len(bad := np.flatnonzero(values.notna() & numbers.isna())):
            row = bad[0]
            sheet_row = table.attrs["csv_rows"][row] if "csv_rows" in table.attrs else row + 2
            fix = "Use a number, such as seconds or days since the start." if column == "time" else "Replace it with a number."
            raise ValueError(f"Column {label(column)} needs numbers. Row {sheet_row} has {label(values.iloc[row], 96)}. {fix}")
        table[column] = numbers.replace([np.inf, -np.inf], np.nan)
    clean = table.dropna()
    counts = table.groupby("individual", observed=True).size()
    if len(counts) < LEAST_PEOPLE:
        raise ValueError(f"The table has {len(counts)} people. It needs at least {LEAST_PEOPLE} because each person's signal is compared "
                         "with strangers' signals. Add measurements from more people.")
    grouped = clean.groupby("individual", observed=True)
    groups = {k: g for k, g in grouped if len(g) >= LEAST_POINTS}
    people = {k: g.sort_values("time") for k, g in groups.items() if g["outcome"].std() > 0}
    if len(people) < LEAST_PEOPLE:
        problems = []
        if len(groups) < LEAST_PEOPLE:
            sizes = grouped.size().reindex(counts.index, fill_value=0)
            short = listed(f"{label(k)} ({n})" for k, n in sizes.items() if n < LEAST_POINTS)
            problems.append(f"At least {LEAST_PEOPLE} people need {LEAST_POINTS} complete rows each. Here {len(groups)} have that many. Fewer: {short}.")
            empty = table.isna().sum()
            if len(clean) < len(table):
                problems.append(f"Rows left out because of empty cells: {len(table) - len(clean)}. Empty cells by column: "
                                + listed(f"{label(c)} ({n})" for c, n in empty.items() if n) + ".")
        if constant := [label(k) for k in groups if k not in people]:
            problems.append(f"Outcome never changes for {listed(constant)}. Use measurements where the outcome varies for at least {LEAST_PEOPLE} people.")
        raise ValueError(" ".join(problems)[:600])
    D = [(g["time"].to_numpy(float) - g["time"].iloc[0], g[signals].to_numpy(float), g["outcome"].to_numpy(float)) for g in people.values()]
    w.GAP = gap or 2 * float(np.median(np.concatenate([np.diff(t) for t, _, _ in D])))
    n, own, far, yes = len(D), np.full((len(D),) * 2, np.nan), np.full((len(D),) * 2, np.nan), np.full((len(D),) * 2, np.nan)
    for b, (tb, Zb, y) in enumerate(D):
        for a, (ta, Za, _) in enumerate(D):
            i, j = w.match(ta, tb) if a != b else (np.arange(len(tb)),) * 2
            if len(i) < LEAST_POINTS or y[j].std() == 0:
                continue
            rng = np.random.default_rng([seed, a, b])
            folds = np.array_split(rng.permutation(len(j)), w.FOLDS)
            R = w.r2(Za[i], np.column_stack([y[j]] + [rng.permutation(y[j]) for _ in range(draws)]), folds)
            yes[a, b] = (1 + (R[1:] >= R[0]).sum()) / (1 + draws) < 0.05
            if a != b:
                far[a, b], own[a, b] = R[0], w.r2(Zb[j], y[j][:, None], folds)[0]
    off, ok = ~np.eye(n, dtype=bool), np.isfinite(far)
    use = ok.sum(0) >= LEAST_PEOPLE - 1
    if use.sum() < LEAST_PEOPLE:
        raise ValueError(f"Too few people overlap in time with a gap of {w.GAP:g}. Give a larger gap to match points farther apart.")
    score = np.array([np.mean((own > far)[ok[:, b], b]) - 0.5 for b in np.where(use)[0]])
    p = float(wilcoxon(score, alternative="greater").pvalue) if np.any(score) else 1.0
    alarm, mine = float(np.nanmean(yes[off])), float(np.mean(np.diag(yes)))
    grid = lambda m, f: [[None if not np.isfinite(v) else f(v) for v in row] for row in m.T]
    every = {"pairs": {"people": [str(k) for k in people], "usual_test_yes": grid(yes, int),
                       "own_minus_stranger_r2": grid(own - far, lambda v: round(float(v), 3))}} if pairs else {}
    return {"individuals": n, "impossible_pairs": int(ok.sum()), "usual_test_false_alarms": round(alarm, 3), "usual_test_yes_to_own_signal": round(mine, 3),
            "own_beats_strangers": f"{int((score > 0).sum())} of {len(score)} individuals", "p_value": round(p, 5), "supported": bool(p < 0.05),
            "in_words": (f"The usual test says yes to {100 * alarm:.0f}% of impossible pairs (about 5% is sound), so "
                         f"{'its yes means little here' if alarm > 0.1 else 'it can be trusted here'}. People's own signals "
                         f"{'do' if p < 0.05 else 'do not reliably'} beat strangers' signals (p = {p:.2g})."), **every}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table")
    ap.add_argument("--gap", type=float)
    a = ap.parse_args()
    try:
        print(json.dumps(check(read_csv(a.table), a.gap), indent=1))
    except (OSError, ValueError) as e:
        sys.exit(str(e)[:600])

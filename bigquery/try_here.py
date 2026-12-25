"""Runs impossible_pairs.sql on this computer with DuckDB, to check it before BigQuery gives the same table."""
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
db = duckdb.connect()
db.execute("CREATE SCHEMA impossible_pairs")
db.execute(f"CREATE TABLE impossible_pairs.events AS SELECT * FROM read_csv('{HERE / 'events.csv'}')")
out = db.execute((HERE / "impossible_pairs.sql").read_text()).df()
print(out.to_string(index=False))
out.to_csv(HERE / "expected.csv", index=False)

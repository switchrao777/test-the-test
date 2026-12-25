"""Two made-up tables to try the check on. In drift.csv everything only drifts, so no claim is true.
In real.csv the outcome also follows the first signal.

    python examples/make_examples.py
"""
from pathlib import Path

import numpy as np
import pandas as pd


def table(real, people=12, n=200, seed=0):
    rng, parts = np.random.default_rng(seed), []

    def slow():
        return np.convolve(rng.normal(size=n + 60), np.ones(61) / 61 ** 0.5, "valid")
    for k in range(people):
        x = np.column_stack([slow() + 0.5 * rng.normal(size=n) for _ in range(3)])
        y = slow() + 0.5 * rng.normal(size=n) + (x[:, 0] if real else 0)
        parts.append(pd.DataFrame({"individual": f"p{k + 1:02d}", "time": np.arange(n) * 10, "outcome": y, "heart": x[:, 0], "skin": x[:, 1], "motion": x[:, 2]}))
    return pd.concat(parts, ignore_index=True).round(3)


if __name__ == "__main__":
    for name in ("drift", "real"):
        table(name == "real").to_csv(Path(__file__).resolve().parent / f"{name}.csv", index=False)

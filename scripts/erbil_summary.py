"""Paired household intervals on seed-averaged errors."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd


def summarize(folder):
    raw = pd.read_csv(folder / "lstm_homes.csv")
    paired = raw.pivot(index=["home", "seed"], columns="method", values="MAE_kWh")
    if (
        paired.shape != (114, 5)
        or paired.isna().any().any()
        or not (paired.groupby(level=0).size() == 3).all()
    ):
        raise ValueError("Incomplete paired experiment")
    averages = paired.groupby(level=0).mean()
    draws = np.random.default_rng(42).integers(0, len(averages), (10000, len(averages)))
    out = []
    for method in averages.columns:
        d = (averages.fedavg_10r - averages[method]).to_numpy()
        low, high = np.quantile(d[draws].mean(1), [0.025, 0.975])
        seeds = paired[method].groupby(level=1).mean()
        out.append(
            [method, seeds.mean(), seeds.std(), d.mean(), low, high, (d < 0).sum()]
        )
    table = pd.DataFrame(
        out,
        columns=[
            "method",
            "mean_MAE_kWh",
            "seed_SD",
            "delta_10r_minus_method",
            "lower_95",
            "upper_95",
            "homes_10r_better",
        ],
    )
    table.to_csv(folder / "lstm_summary.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))

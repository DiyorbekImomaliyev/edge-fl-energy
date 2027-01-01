"""KAHRAMAA, Total Electricity Consumption by Sectors (CC BY).
https://www.data.gov.qa/explore/dataset/total-electricity-consumption-by-sectors/
Two aggregate series, one-process simulation. No household-level inference.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.windows import make_windows
from src.evaluation.metrics import mae, rmse, mape
from src.federated.fedavg import run_fedavg
from src.models.lstm import LSTMForecaster, train_epochs, predict

SECTORS = ("Residential (Qatari)", "Residential (Non Qatari)")
DATES = pd.date_range("2020-01", "2025-12", freq="MS")


def prepare(frame):
    clients = {}
    for sector in SECTORS:
        rows = frame.loc[frame.sector == sector]
        dates = pd.to_datetime(rows.year.astype(str) + "-" + rows.month, format="%Y-%B")
        series = pd.Series(rows.value.to_numpy(dtype=float), index=dates).sort_index()
        if not series.index.equals(DATES) or not np.isfinite(series).all() or (series < 0).any():
            raise ValueError(f"Expected one finite nonnegative reading per month for {sector}")
        values = series.to_numpy() / 1e6  # kWh to GWh
        x, y, _ = make_windows(values, 12)
        scale = values[:60].mean()
        if scale <= 0:
            raise ValueError("Training mean must be positive")
        # Learn the change from the same month last year.
        clients[sector] = dict(x_train=x[:48] / scale, y_train=(y[:48] - x[:48, 0]) / scale,
                               x_test=x[48:], actual=y[48:], scale=scale)
    return clients


def forecast(clients, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = LSTMForecaster(hidden_size=4)

    def train(local, x, y, epochs):
        train_epochs(local, x, y, epochs, 0.005, 16, generator)

    run_fedavg(model, clients, 30, 2, 1, train, np.random.default_rng(seed))
    return {name: c["x_test"][:, 0] + c["scale"] * predict(model, c["x_test"] / c["scale"])
            for name, c in clients.items()}


def run(path, out):
    torch.set_num_threads(1)
    clients = prepare(pd.read_csv(path, sep=";", encoding="utf-8-sig"))
    estimates = [forecast(clients, seed) for seed in (42, 43, 44)]
    tables = []
    for name, c in clients.items():
        tables.append(pd.DataFrame(dict(sector=name, month=DATES[-12:].strftime("%Y-%m"),
                                        actual=c["actual"], previous_month=c["x_test"][:, -1],
                                        last_year=c["x_test"][:, 0],
                                        fedavg=np.mean([e[name] for e in estimates], axis=0))))
    data = pd.concat(tables, ignore_index=True)
    scores = []
    for name, part in [*data.groupby("sector"), ("Pooled", data)]:
        for method in ("previous_month", "last_year", "fedavg"):
            y, pred = part.actual.to_numpy(), part[method].to_numpy()
            scores.append([name, method, len(y), mae(y, pred), rmse(y, pred), mape(y, pred)])
    metrics = pd.DataFrame(scores, columns=["sector", "method", "n", "MAE_GWh", "RMSE_GWh", "MAPE_pct"])
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "qatar_predictions_GWh.csv", index=False)
    metrics.to_csv(out / "qatar_metrics.csv", index=False)
    print(hashlib.sha256(path.read_bytes()).hexdigest())
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.csv, args.output)

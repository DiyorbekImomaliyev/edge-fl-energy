"""Matched stochastic updates on ESHED-38 v2, using the existing daily split."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.erbil_daily import LAGS, TEST, load
from src.models.lstm import LSTMForecaster

STEPS = 200
SEEDS = (42, 43, 44)


def windows(y):
    train = y[:, :-TEST]
    mu = train.mean(1, keepdims=True)
    sd = train.std(1, keepdims=True)
    if (sd <= 0).any():
        raise ValueError("Constant training series")
    z = torch.tensor((y - mu) / sd, dtype=torch.float32)
    w = z.unfold(1, LAGS + 1, 1)
    return w[:, :-TEST], w[:, -TEST:, :-1], mu, sd


def fit(train, test, seed, mode, steps=STEPS):
    torch.manual_seed(seed)
    n = len(train)
    pooled = mode == "pooled"
    rounds = mode if isinstance(mode, int) else 0
    if rounds and steps % rounds:
        raise ValueError("Uneven synchronization")
    initial = LSTMForecaster(hidden_size=4)
    import copy

    models = [copy.deepcopy(initial) for _ in range(1 if pooled else n)]
    params = [list(m.parameters()) for m in models]
    size = sum(p.numel() * p.element_size() for p in params[0])
    rng = torch.Generator().manual_seed(seed + 100)
    start = perf_counter()
    for step in range(1, steps + 1):
        idx = torch.randint(train.shape[1], (n, 64), generator=rng)
        batch = train[torch.arange(n)[:, None], idx]
        if pooled:
            batch = batch.reshape(1, -1, LAGS + 1)
        for model, b in zip(models, batch):
            model.zero_grad(set_to_none=True)
            loss = (model(b[:, :-1]) - b[:, -1]).square().mean()
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(p.grad, alpha=-0.1)
        if rounds and step % (steps // rounds) == 0:
            with torch.no_grad():
                for group in zip(*params):
                    avg = torch.stack(group).mean(0)
                    for p in group:
                        p.copy_(avg)
    elapsed = perf_counter() - start
    with torch.no_grad():
        pred = torch.stack([models[0 if pooled else i](x) for i, x in enumerate(test)])
    return pred.numpy(), elapsed, 2 * n * size * rounds if rounds else None


def run(y, out):
    torch.set_num_threads(1)
    tr, te, mu, sd = windows(y)
    results = []
    homes = []
    out.mkdir(exist_ok=True, parents=True)
    for seed in SEEDS:
        for mode in ("pooled", "local", 200, 40, 10):
            pred, seconds, payload = fit(tr, te, seed, mode)
            if mode == "pooled":
                ref = pred
            if mode == 200:
                np.testing.assert_allclose(pred, ref, atol=1e-4, rtol=0)
            error = pred * sd + mu - y[:, -TEST:]
            if not np.isfinite(error).all():
                raise ValueError("Training failed")
            name = f"fedavg_{mode}r" if isinstance(mode, int) else mode
            results.append(
                [
                    seed,
                    name,
                    np.abs(error).mean(),
                    np.sqrt((error**2).mean()),
                    seconds,
                    payload,
                ]
            )
            print(results[-1], flush=True)
            homes.extend(
                [seed, name, i, v] for i, v in enumerate(np.abs(error).mean(1), 1)
            )
            pd.DataFrame(
                results,
                columns=[
                    "seed",
                    "method",
                    "MAE_kWh",
                    "RMSE_kWh",
                    "training_seconds",
                    "estimated_bytes",
                ],
            ).to_csv(out / "lstm_runs.csv", index=False)
    pd.DataFrame(homes, columns=["seed", "method", "home", "MAE_kWh"]).to_csv(
        out / "lstm_homes.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(load(args.workbook), args.output)

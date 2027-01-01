import zipfile, xml.etree.ElementTree as ET


def rows(path, sheet=1):
    with zipfile.ZipFile(path) as book:
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            for _, n in ET.iterparse(book.open("xl/sharedStrings.xml")):
                if n.tag.endswith("}si"):
                    strings.append("".join(n.itertext()))
                    n.clear()
        for _, n in ET.iterparse(book.open(f"xl/worksheets/sheet{sheet}.xml")):
            if n.tag.endswith("}row"):
                row = {}
                for c in n:
                    v = c.findtext("{*}v")
                    if v is not None:
                        row[c.get("r").rstrip("0123456789")] = (
                            strings[int(v)] if c.get("t") == "s" else v
                        )
                yield row
                n.clear()


import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.federated.fedavg import weighted_average

SHA = "6af3eedd49abe20ed8e261dce49d192af4f8948f63a0e58cc1042eb83d1f9087"
DATES = pd.date_range("2020-05-14", "2025-06-17")
TEST = 365
LAGS = 14


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected ESHED-38 v2 workbook")
    source = rows(path)
    header = next(source)
    if [header[k] for k in "ABC"] != ["timestamp", "House ID", "kwh"]:
        raise ValueError("Unexpected sheet")
    data = (
        pd.DataFrame(
            [[r.get(k) for k in "ABC"] for r in source], columns=["date", "home", "kwh"]
        )
        .dropna(how="all")
        .astype(float)
    )
    data.date = pd.to_datetime(data.date, unit="D", origin="1899-12-30")
    panel = data.pivot(index="date", columns="home", values="kwh")
    if not panel.index.equals(DATES) or list(panel.columns) != list(range(1, 39)):
        raise ValueError("Unexpected dates or meters")
    if (
        panel.T.duplicated().any()
        or not np.isfinite(panel.values).all()
        or (panel.values < 0).any()
    ):
        raise ValueError("Missing, invalid or duplicate series")
    return panel.to_numpy().T


def prepare(y):
    train = y[:, :-TEST]
    center, scale = train.mean(1, keepdims=True), train.std(1, keepdims=True)
    if (scale == 0).any():
        raise ValueError("Constant training series")
    z = (y - center) / scale
    windows = np.lib.stride_tricks.sliding_window_view(z, LAGS + 1, axis=1)
    x = windows[:, :, :-1]
    x = np.concatenate([x, np.ones_like(x[:, :, :1])], axis=2)
    a, b = x[:, :-TEST], windows[:, :-TEST, -1:]
    return (
        a.transpose(0, 2, 1) @ a / a.shape[1],
        a.transpose(0, 2, 1) @ b / a.shape[1],
        x[:, -TEST:],
        center,
        scale,
    )


def fit(g, h, steps, federated=False):
    # Full-batch gradient descent on half MSE using per-client sufficient statistics.
    weights = np.zeros_like(h)
    for _ in range(200 // steps):
        for _ in range(steps):
            weights -= 0.05 * (g @ weights - h)
        if federated:
            states = [{"w": w} for w in weights]
            weights[:] = weighted_average(states, [1] * len(states))["w"]
    return weights


def evaluate(y, out):
    g, h, x, center, scale = prepare(y)
    truth = y[:, -TEST:]
    preds = {"yesterday": y[:, -TEST - 1 : -1], "last_week": y[:, -TEST - 7 : -7]}
    models = {"local": fit(g, h, 1), "pooled": fit(g.mean(0), h.mean(0), 1)}
    for steps in (1, 5, 20):
        models[f"fedavg_{200 // steps}r"] = fit(g, h, steps, True)
    for name, w in models.items():
        preds[name] = (x @ w).squeeze(-1) * scale + center
        if not np.isfinite(preds[name]).all():
            raise ValueError("Unstable fit")
    np.testing.assert_allclose(preds["pooled"], preds["fedavg_200r"], atol=1e-9, rtol=0)
    scores = []
    home = {}
    for name, prediction in preds.items():
        err = prediction - truth
        home[name] = np.abs(err).mean(1)
        rounds = int(name.split("_")[1][:-1]) if name.startswith("fedavg") else 0
        payload = rounds * len(y) * 2 * (LAGS + 1) * 8 if rounds else None
        scores.append(
            [
                name,
                home[name].mean(),
                np.sqrt((err**2).mean()),
                int((home[name] < home["yesterday"]).sum()),
                payload,
            ]
        )
    frame = pd.DataFrame(
        scores,
        columns=[
            "model",
            "MAE_kWh",
            "RMSE_kWh",
            "homes_beating_yesterday",
            "estimated_weight_bytes",
        ],
    )
    out.mkdir(exist_ok=True, parents=True)
    frame.to_csv(out / "erbil_scores.csv", index=False)
    pd.DataFrame(home).to_csv(out / "erbil_home_MAE.csv", index=False)
    ids = np.random.default_rng(42).integers(0, len(y), size=(10000, len(y)))
    comparisons = []
    for other in ("yesterday", "local", "pooled", "fedavg_40r", "fedavg_200r"):
        delta = home["fedavg_10r"] - home[other]
        lo, hi = np.quantile(delta[ids].mean(axis=1), [0.025, 0.975])
        comparisons.append([other, delta.mean(), lo, hi, int((delta < 0).sum())])
    paired = pd.DataFrame(
        comparisons,
        columns=[
            "reference",
            "MAE_10r_minus_reference_kWh",
            "lower_95",
            "upper_95",
            "homes_10r_better",
        ],
    )
    paired.to_csv(out / "erbil_paired.csv", index=False)
    print(frame.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evaluate(load(args.workbook), args.output)

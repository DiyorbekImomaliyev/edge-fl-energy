# Synchronization frequency and household forecasting error in Erbil

## Results

Across 13,870 household-days, reducing LSTM synchronization from 200 to 10 rounds decreased estimated model traffic by 95% and increased mean absolute error (MAE) by 0.089 kWh per household-day, or 1.52%. The paired household bootstrap interval for this increase was 0.060 to 0.121 kWh. Of 38 homes, 36 had higher seed-averaged error at 10 rounds. Ten rounds improved on local training in 26 homes, but the mean difference of −0.099 kWh had an interval spanning zero (−0.263 to 0.075).

| LSTM training | Mean MAE (kWh) | SD across seeds | Estimated model MB |
|---|---:|---:|---:|
| Centralized | 5.847 | 0.161 | — |
| Local | 6.035 | 0.107 | — |
| 200 rounds | 5.847 | 0.161 | 7.114 |
| 40 rounds | 5.909 | 0.135 | 1.423 |
| 10 rounds | 5.936 | 0.131 | 0.356 |

![Forecast error and payload for both models](Erbil_comparison.png)

The previous linear model at 10 rounds achieved 5.418 kWh MAE with 0.0912 MB. It had lower error and fewer transmitted bytes than every federated LSTM configuration tested. The linear model used full batches, while the LSTM used sampled minibatches. This comparison describes the tested configurations and cannot isolate architecture effects. The most useful next experiment is to compare these models on physical devices while recording actual traffic, elapsed time and energy under the same workload.

## Experimental design

We used the same 38 homes and rolling forecasts as in the linear experiment. Each home contributed 1,482 training windows and 365 test windows. For each target from 18 June 2024 through 17 June 2025, we used the preceding 14 observed daily loads. We standardized loads separately per home using only observations through 17 June 2024 and reversed the transformation before scoring. There was no refitting during evaluation.

A single-layer LSTM with four hidden units and a linear output contained 117 float32 parameters. For each seed (42, 43, 44), all methods started with identical weights and sampled the same 64 windows per household with replacement at each of 200 steps. We minimized mean squared error by SGD with learning rate 0.1 and no momentum. The pooled model concatenated the 38 minibatches at each step. Local models trained independently. All 38 clients participated in every FedAvg round with equal weights because their sample counts matched. Synchronization every 1, 5 or 20 steps gave 200, 40 or 10 rounds. This controls the number of training examples within the LSTM comparison.

The one-step schedule and pooled SGD should agree because gradients are averaged at identical weights. The script checks every standardized forecast to absolute tolerance 0.0001. The payload calculation counts a download and upload per client per round, or 38 × 2 × 117 × 4 bytes. It excludes transport overhead and a separate final broadcast. The simulator runs sequentially on one machine. The timing column records training-loop wall time under variable system load and should not be interpreted as deployment latency or energy.

We averaged absolute errors over the test year and then over seeds for each household. For each comparison we resampled 38 paired households with replacement 10,000 times (seed 42) and report percentile intervals. This keeps each home's time series together. It does not account for common weather shocks, model refitting or new test years. The three runs reuse the same 38 homes. The earlier linear analysis already used this test year, so the comparison is exploratory.
## Reproduction

The source is Jaf, T. and Hamarash, I. I. (2026), *Erbil Smart Home Energy Dataset – 38 houses*, [Mendeley Data, version 2](https://doi.org/10.17632/dkts3x2yh5.2), CC BY 4.0. We used only the meter index, date and daily kWh. The original workbook is excluded from the code archive. The loader checks its SHA-256. Save the extracted workbook as data/raw/erbil_v2.xlsx in the repository. Run from the repository root with the project environment activated.

```sh
python scripts/erbil_daily.py data/raw/erbil_v2.xlsx data/processed/erbil
python scripts/erbil_lstm.py data/raw/erbil_v2.xlsx data/processed/erbil_lstm
python scripts/erbil_summary.py data/processed/erbil_lstm
python scripts/erbil_figure.py data/processed/erbil data/processed/erbil_lstm
python -m pytest tests/test_erbil_daily.py tests/test_erbil_lstm.py
```

The original run used Python 3.13.9, PyTorch 2.15.0, NumPy 2.5.4 and pandas 3.1.1. The base repository revision was 3fe7376 with additional local scripts and tests. The ZIP contains those Erbil scripts and tests for use with the existing repository. The files lstm_runs.csv and lstm_homes.csv give individual runs and household errors. In lstm_summary.csv a positive difference means higher error for 10 rounds than for the reference method.
The figure was rendered separately with system Python because the project environment lacked Matplotlib. Use an environment with Matplotlib, pandas and NumPy for the plotting command.

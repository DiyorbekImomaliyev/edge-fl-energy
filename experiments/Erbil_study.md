# Daily residential electricity forecasting in Erbil

## Findings for the paper

Across 13,870 one-day-ahead forecasts for 38 homes, reducing synchronization from 200 to 10 rounds reduced estimated model payload by 95% at fixed local update count. Mean absolute error (MAE) increased by 0.0145 kWh per household-day (paired household bootstrap 95% interval 0.0094 to 0.0200). Ten-round FedAvg outperformed previous-day persistence in 36 of 38 homes. Its mean advantage over separately trained local models was small and uncertain (difference −0.0453 kWh, interval −0.1146 to 0.0183). The results support a communication–accuracy trade-off within this sample. They do not demonstrate lower device energy use or superiority to local training.

| Method | MAE (kWh) | Root mean squared error (kWh) | Estimated model bytes |
|---|---:|---:|---:|
| Previous day | 6.8340 | 9.7878 | — |
| Same weekday last week | 6.9923 | 9.9457 | — |
| Local | 5.4629 | 7.6543 | — |
| Pooled | 5.4031 | 7.5732 | — |
| FedAvg, 200 rounds | 5.4031 | 7.5732 | 1,824,000 |
| FedAvg, 40 rounds | 5.4116 | 7.5774 | 364,800 |
| FedAvg, 10 rounds | 5.4176 | 7.5806 | 91,200 |

## Data and protocol

Jaf, Truska and Hamarash, Ibrahim Ismael (2026). *Erbil Smart Home Energy Dataset – 38 houses [ESHED-38 (2020–2025)]*, Mendeley Data, V2. [doi:10.17632/dkts3x2yh5.2](https://doi.org/10.17632/dkts3x2yh5.2). CC BY 4.0. We extracted date, house identifier and daily consumption, reshaped the series and computed forecasts and errors. No survey or weather fields were used.

All 38 homes had 1,861 consecutive days from 14 May 2020 through 17 June 2025. We retained all 70,718 readings, including 90 zeros of unknown cause, and omitted empty worksheet rows. There were no duplicate household-days or missing readings. Zero values make percentage error problematic.

Each home supplied 1,482 training targets after the first 14 days of history. Each model forecast the final 365 days from 18 June 2024 through 17 June 2025 using the preceding 14 actual daily loads. Training ended on 17 June 2024. Each home used its own training mean and standard deviation. Parameters remained fixed during testing. Results describe future days for known homes in Erbil, Iraq. They cannot establish performance for new households or Qatar.

All learned models use linear autoregression with an intercept, zero initialization, half squared error and 200 full-batch gradient steps at learning rate 0.05. FedAvg uses all homes and 1, 5 or 20 steps between synchronizations. Equal sample counts imply equal client weights. One-step averaging matches pooled gradient descent algebraically and predictions agreed within 1e−9 kWh. This is an implementation check. The experiment is separate from the project's LSTM runs.

Paired intervals use 10,000 percentile bootstrap resamples of 38 whole homes with replacement (seed 42), keeping each home's test year intact. They describe variation across sampled homes conditional on the fitted models and observed year. Shared weather, selection bias, retraining variation and year-to-year changes limit generalization. Comparisons are exploratory.

The single-process simulation counts 15 float64 parameters × 8 bytes × 38 homes × 2 directions per round. This excludes transport overhead, retries and any additional final distribution. No device power, network traffic or privacy guarantee was measured.

## Reproduction

Download version 2 from the DOI above, extract the workbook and save it as data/raw/erbil_v2.xlsx. The script checks the publisher's SHA-256. From the repository root run

```sh
.venv/bin/python scripts/erbil_daily.py data/raw/erbil_v2.xlsx data/processed/erbil
.venv/bin/python -m pytest -q
```

The scores file reports pooled errors. The home file gives MAE in ascending meter order. Paired differences subtract each reference MAE from ten-round FedAvg MAE, so negative values favor ten rounds.

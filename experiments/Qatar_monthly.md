# Qatar residential electricity forecasts for 2025

The same month a year earlier gave the lowest pooled mean absolute error (82.41 GWh). The FedAvg ensemble was close (82.60 GWh). With only 24 forecasts from two related national series, this result does not establish an advantage for federated learning.

## Data and evaluation

[KAHRAMAA, Total Electricity Consumption by Sectors](https://www.data.gov.qa/explore/dataset/total-electricity-consumption-by-sectors/) (CC BY). The download contains 576 monthly totals across eight sectors. We selected 144 readings across the two residential categories and converted kWh to GWh. Each category acts as a simulated client in one process. No household records, physical networking or energy measurements were used.

Training spans January 2020 through December 2024. Each client uses 48 training examples and scales by its own training mean. A four-unit LSTM predicts the change from the same month one year earlier using the preceding 12 months. Each of three seeded runs (42, 43, 44) uses 30 FedAvg rounds with both clients, one local epoch per round, Adam at 0.005 and batches of 16. The final forecast averages the three predictions.

For each month of 2025, the model uses actual readings available through the previous month. Model parameters remain fixed. These are rolling one-month-ahead forecasts. Pooled errors give each category-month equal weight. MAE is mean absolute error, RMSE is root mean squared error, and MAPE is mean absolute percentage error.

## Reproduce from the repository root

```sh
curl -fsSL 'https://www.data.gov.qa/api/explore/v2.1/catalog/datasets/total-electricity-consumption-by-sectors/exports/csv' -o data/raw/qatar_2020_2025.csv
.venv/bin/python scripts/qatar_monthly.py data/raw/qatar_2020_2025.csv data/processed/qatar_monthly
```

Original CSV SHA-256 is 8f95c1a54272e7129ad45e6f19ca522078bad16bce35921d9ce2de345e6a9e68. The script checks for exactly one reading per residential category per month during 2020–2025. A later portal release may require filtering to those years.

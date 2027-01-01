# EXP-009: FedAvg LSTM on 1,000 Smart-Grid Smart-City homes, one seed

## Objective

Run the EXP-002 comparison on ten times more homes than before, to see whether the result (FedAvg followed by fine-tuning beats training each home alone) holds at this size.

## Data

"Smart-Grid Smart-City Customer Trial Data", Australian Government: half-hourly smart meter readings for 13,735 homes in New South Wales (Sydney, Newcastle and nearby). Open data (Creative Commons Attribution 3.0 Australia). See `data/README.md` for the download.

- Household use is general supply plus controlled load (off-peak water heaters). The generation columns are not used.
- Period: 1 September 2013 to 28 February 2014, hourly (4,344 hours per home), the months with the most homes.
- 13,353 homes have readings in the period and 11,482 are complete. 1,726 have a gap longer than two hours and 145 are zero in more than half of the hours; these are left out. Gaps of one or two hours are filled by straight-line interpolation.
- 1,000 homes chosen with seed 42 from the 11,482. Mean use is 0.68 kWh per hour.
- Test period: the last quarter, from 14 January 2014 (1,086 hours per home).
- Dataset ID `D004` is a placeholder: the Dataset Register in Drive has no row for it yet.

## Command

```bash
python scripts/prepare_sgsc.py --input data/raw/sgsc/cd_interval_reading.csv.7z
python scripts/run_experiment.py --config configs/EXP-009_sgsc_1000_homes_fedavg_lstm.yaml --seed 42
```

## Key metrics

Run `20261130-120522` (seed 42). Settings are those of EXP-002 with one change: 100 homes train in each round instead of 10, which keeps the share at 10% of the homes. Nothing was tuned on this data. Test period, mean over the 1,000 homes, kWh per hour. Lower is better.

| Approach | RMSE | MAE |
|---|---|---|
| Persistence | 0.6054 | 0.3496 |
| Local-only | 0.4879 | 0.3174 |
| Centralised (not private) | 0.4847 | 0.2949 |
| FedAvg | 0.5153 | 0.3374 |
| FedAvg then fine-tuning | 0.4673 | 0.3010 |

- FedAvg then fine-tuning has the lowest RMSE: 4.2% lower than local-only (MAE 5.1% lower).
- The centralised model has the lowest MAE (0.2949). Its RMSE is 0.6% lower than local-only and 3.7% higher than fine-tuned FedAvg.
- Plain FedAvg is worse than local-only (RMSE 5.6% higher, MAE 6.3% higher).
- The order on RMSE is the same as with 100 Sydney homes in EXP-005. The gain of fine-tuned FedAvg over local-only is 4.2% here against 3.2% there (mean of three seeds). The homes, the year and the number of homes per round all differ, so this does not show that more homes cause a larger gain.
- The 30 federated rounds took 1,997 seconds on one laptop while other runs shared it. Sending the model down and up would be 103 MiB in total over all rounds (worked out from the model size; nothing is really sent).

## Limits

- One seed. The earlier experiments show seed-to-seed changes of up to about 0.015 in RMSE, but that was not measured here.
- 1,000 of the 11,482 complete homes, one region, one summer.
- The trial gave some homes special tariffs, displays or rebates. These homes are not separated out.
- The data dictionary does not say whether a reading's time is the start or the end of its half hour. The times are used as written, so the hours may be shifted by 30 minutes for every home alike.
- The training period is spring and early summer and the test period is high summer.
- Settings come from tuning on London data. No weather inputs.
- The run was started on commit `b4eda97` while result files of EXP-005 were not yet committed, so the run record says "uncommitted changes". The code was as committed.
- Simulated on one laptop; no edge devices, and no real communication or energy cost measured.

## Report

No Drive report yet, and the Experiment Log has no row for EXP-009 (the ID is the next free one, not taken from the log).

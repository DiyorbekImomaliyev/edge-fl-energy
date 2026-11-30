# EXP-005: FedAvg LSTM on 100 Sydney homes (Ausgrid), three seeds

## Objective

Check whether the EXP-002 and EXP-004 result (FedAvg followed by fine-tuning beats training each home alone) also holds on a third dataset from a warm climate: 100 homes in and around Sydney, Australia, with the test period in high summer.

## Data

Ausgrid "Solar home electricity data": 300 homes with rooftop solar, half-hourly, 1 July 2010 to 30 June 2013. Open data (Creative Commons Attribution 3.0 Australia), so unlike the Pecan Street data it may be shared with the team. See `data/README.md` for the download.

- Household use is general consumption plus controlled load (off-peak water heaters). Solar generation is metered separately and is not used.
- Period: 1 September 2010 to 28 February 2011, hourly (4,344 hours per home). All 300 homes are complete for it; nothing was filled in.
- 100 homes chosen with seed 42. 48 of them have a controlled load meter. Mean use is 0.71 kWh per hour.
- Test period: the last quarter, from 14 January 2011 (1,086 hours per home).
- Check: the prepared 2010-2011 year gives a mean of 6,980 kWh and a median of 6,362 kWh per home, the same as the figures in Ausgrid's notes.
- Dataset ID `D003` is a placeholder: the Dataset Register in Drive has no row for it yet.

## Command

```bash
python scripts/prepare_ausgrid.py --input data/raw/ausgrid
python scripts/run_experiment.py --config configs/EXP-005_ausgrid_sydney_fedavg_lstm.yaml --seed 42
python scripts/run_experiment.py --config configs/EXP-005_ausgrid_sydney_fedavg_lstm.yaml --seed 43
python scripts/run_experiment.py --config configs/EXP-005_ausgrid_sydney_fedavg_lstm.yaml --seed 44
```

## Key metrics

Runs `20261130-091527` (seed 42), `20261130-092610` (seed 43) and `20261130-093634` (seed 44). Settings are those of EXP-002; nothing was tuned on this data. Test period, mean over the 100 homes, kWh per hour. Lower is better.

RMSE:

| Approach | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| Persistence | 0.6340 | 0.6340 | 0.6340 | 0.6340 |
| Local-only | 0.5608 | 0.5633 | 0.5602 | 0.5614 |
| Centralised (not private) | 0.5546 | 0.5471 | 0.5576 | 0.5531 |
| FedAvg | 0.6005 | 0.5890 | 0.5855 | 0.5917 |
| FedAvg then fine-tuning | 0.5399 | 0.5411 | 0.5487 | 0.5433 |

MAE:

| Approach | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| Persistence | 0.3507 | 0.3507 | 0.3507 | 0.3507 |
| Local-only | 0.3391 | 0.3411 | 0.3394 | 0.3398 |
| Centralised (not private) | 0.3284 | 0.3331 | 0.3284 | 0.3300 |
| FedAvg | 0.3772 | 0.3771 | 0.3586 | 0.3710 |
| FedAvg then fine-tuning | 0.3235 | 0.3217 | 0.3277 | 0.3243 |

- FedAvg then fine-tuning is the best approach with every seed. Against local-only its RMSE is 3.7%, 3.9% and 2.0% lower (mean RMSE 3.2% lower) and its MAE 4.6%, 5.7% and 3.5% lower (mean MAE 4.6% lower).
- Plain FedAvg is worse than local-only with every seed (RMSE 4.5% to 7.1% higher), and its MAE is worse than persistence with every seed.
- The centralised model is a little better than local-only with every seed (RMSE 0.5% to 2.9% lower), and worse than fine-tuned FedAvg with every seed. On Austin (EXP-004) it was worse than local-only.
- This is the third dataset where the order "fine-tuned FedAvg best, plain FedAvg worse than local-only" comes out: London (EXP-002), Austin (EXP-003, EXP-004) and now Sydney.

## Limits

- 100 homes from one region and one summer. Every home has solar panels, and Ausgrid says the sample may not represent its customers.
- The training period is spring and early summer, the test period is high summer, so the test weather is hotter than most of the training weather. All approaches face the same split.
- Settings come from tuning on London data. No weather inputs.
- Sydney is warm, not hot like the Gulf: housing, tariffs and air conditioning use differ.
- Errors cannot be compared in kWh with the London or Austin runs: mean use is 0.71 kWh per hour here, against 0.47 (London) and 1.83 (Austin).
- Seed 42 ran on commit `b60457c`. Seeds 43 and 44 ran while the code for EXP-006 was being written, on the working tree that became commit `b4eda97`. That commit does not change the five approaches used here (a test checks their numbers stay the same when the new methods are added).
- Simulated on one laptop; no edge devices, and no communication or energy cost measured.

## Report

No Drive report yet, and the Experiment Log has no row for EXP-005 (the ID is the next free one, not taken from the log).

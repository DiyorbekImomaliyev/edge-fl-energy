# EXP-007: six federated methods on 100 Sydney homes, three seeds

## Objective

Compare FedAvg with five other federated methods on the same homes, period and settings as EXP-005: FedProx, FedAvgM, FedAdam, SCAFFOLD and FedPer (see `src/federated/strategies.py` for what each one does).

## Data

The 100 Ausgrid solar homes and the period of EXP-005 (September 2010 to February 2011, hourly, test period from 14 January 2011). Mean use is 0.71 kWh per hour.

## Settings

Everything is as in EXP-005: 10 homes per round, 30 rounds, 5 local epochs, 3 fine-tuning epochs, the same LSTM. Each new method has one setting of its own, chosen on the London validation period only (`experiments/EXP-006_lcl_fl_methods/tuning/`); the test periods were not used to choose anything.

| Method | Setting | Values tried | Chosen |
|---|---|---|---|
| FedProx | strength of the pull towards the global model | 0.0001, 0.001, 0.01, 0.1 | 0.0001 |
| FedAvgM | server momentum | 0.5, 0.9 | 0.5 |
| FedAdam | server step size | 0.003, 0.01, 0.03, 0.1, 0.3 | 0.03 |
| SCAFFOLD | step size of its local SGD steps | 0.003, 0.01, 0.03, 0.1, 0.3 | 0.03 |

On the London validation period none of the new methods beat plain FedAvg on RMSE (FedAvg 0.2830, FedProx 0.2833, FedAvgM 0.2831, FedAdam 0.2850, SCAFFOLD 0.3136). For FedProx the smallest strength tried was the best, which is the value closest to plain FedAvg.

Every method picks the same homes in each round for a given seed.

## Command

```bash
python scripts/prepare_ausgrid.py --input data/raw/ausgrid
python scripts/run_experiment.py --config configs/EXP-007_ausgrid_sydney_fl_methods.yaml --seed 42   # and 43, 44
python scripts/run_experiment.py --config configs/EXP-007_ausgrid_sydney_fl_methods.yaml --seed 42 --approaches scaffold,scaffold_finetuned   # and 43, 44
```

## Key metrics

Runs `20261130-103633` (seed 42), `20261130-114728` (seed 43), `20261130-124739` (seed 44). Test period, mean over the 100 homes, kWh per hour. Lower is better. "Then fine-tuning" means 3 more epochs on each home's own data. FedPer always ends with 3 epochs on each home's own last layer.

RMSE:

| Approach | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| Persistence | 0.6340 | 0.6340 | 0.6340 | 0.6340 |
| Local-only | 0.5608 | 0.5633 | 0.5602 | 0.5614 |
| Centralised (not private) | 0.5546 | 0.5471 | 0.5576 | 0.5531 |
| FedAvg | 0.6005 | 0.5890 | 0.5855 | 0.5917 |
| FedProx | 0.6109 | 0.5976 | 0.5875 | 0.5987 |
| FedAvgM | 0.5968 | 0.5848 | 0.5877 | 0.5898 |
| FedAdam | 0.5930 | 0.5823 | 0.5928 | 0.5894 |
| FedAvg then fine-tuning | 0.5399 | 0.5411 | 0.5487 | 0.5433 |
| FedProx then fine-tuning | 0.5487 | 0.5536 | 0.5497 | 0.5506 |
| FedAvgM then fine-tuning | 0.5387 | 0.5428 | 0.5399 | 0.5405 |
| FedAdam then fine-tuning | 0.5498 | 0.5470 | 0.5457 | 0.5475 |
| FedPer | 0.5492 | 0.5492 | 0.5488 | 0.5491 |

MAE:

| Approach | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| Persistence | 0.3507 | 0.3507 | 0.3507 | 0.3507 |
| Local-only | 0.3391 | 0.3411 | 0.3394 | 0.3398 |
| Centralised (not private) | 0.3284 | 0.3331 | 0.3284 | 0.3300 |
| FedAvg | 0.3772 | 0.3771 | 0.3586 | 0.3710 |
| FedProx | 0.3694 | 0.3725 | 0.3506 | 0.3641 |
| FedAvgM | 0.3768 | 0.3580 | 0.3575 | 0.3641 |
| FedAdam | 0.3619 | 0.3542 | 0.4100 | 0.3754 |
| FedAvg then fine-tuning | 0.3235 | 0.3217 | 0.3277 | 0.3243 |
| FedProx then fine-tuning | 0.3249 | 0.3278 | 0.3295 | 0.3274 |
| FedAvgM then fine-tuning | 0.3197 | 0.3187 | 0.3207 | 0.3197 |
| FedAdam then fine-tuning | 0.3272 | 0.3244 | 0.3307 | 0.3275 |
| FedPer | 0.3283 | 0.3307 | 0.3312 | 0.3301 |

- **FedAvgM then fine-tuning has the lowest mean RMSE** (0.5405), 3.7% lower than local-only. Against FedAvg then fine-tuning (0.5433) it is 0.2% lower, 0.3% higher and 1.6% lower with seeds 42, 43 and 44 (mean RMSE 0.5% lower). The sign changes between seeds, so the two are about equal here.
- FedProx then fine-tuning: mean RMSE 0.5506, 1.4% higher than FedAvg then fine-tuning (1.6% higher, 2.3% higher and 0.2% higher by seed), and 1.9% lower than local-only.
- FedAdam then fine-tuning: mean RMSE 0.5475, 0.8% higher than FedAvg then fine-tuning (1.8% higher, 1.1% higher and 0.5% lower by seed), and 2.5% lower than local-only.
- FedPer: mean RMSE 0.5491, 1.1% higher than FedAvg then fine-tuning (1.7% higher, 1.5% higher and 0.0% higher by seed). Against local-only it is 2.1% lower, 2.5% lower and 2.0% lower by seed. It sends a little less (10.254 MiB against 10.329 MiB over all rounds), because the last layer stays on the client.
- **Without fine-tuning, every method's shared model is worse than local-only with every seed** (RMSE 3.4% to 8.9% higher). FedProx, FedAvgM and FedAdam do not fix what plain FedAvg lacks; the few local epochs at the end do.
- With fine-tuning, FedAvg, FedProx, FedAvgM and FedAdam all beat local-only on RMSE with every seed.
- The five approaches of EXP-005 give the same numbers here as there for the same seed, so the new code did not change them.

## SCAFFOLD: not a usable result

SCAFFOLD is left out of the tables because it did not train reliably. Its numbers come from separate runs with the corrected code (`20261130-122531` (seed 42), `20261130-123455` (seed 43), `20261130-124045` (seed 44)):

| Seed | SCAFFOLD RMSE | SCAFFOLD then fine-tuning RMSE |
|---|---|---|
| 42 | 174 | 0.8251 |
| 43 | 226 | 0.7786 |
| 44 | 0.9347 | 0.6398 |

- Errors far above persistence mean the shared model blew up during the federated rounds.
- What was tried: (1) the first version used Adam for the local steps and took the wrong control variate; it blew up everywhere. (2) With the right control variate and Adam it still blew up: Adam rescales gradients, so SCAFFOLD's fixed shift keeps pushing the weights. (3) With plain SGD local steps, as in the paper, it trained on the London validation period at step sizes 0.003, 0.01 and 0.03 (best: 0.03, RMSE 0.3136, still worse than FedAvg's 0.2830) and blew up at 0.1 and 0.3. On the test runs above, 0.03 blows up for most or all seeds.
- **The `scaffold` and `scaffold_finetuned` numbers inside the three main run records are from the earlier, wrong versions. Ignore them.**
- Not tried yet: a smaller step size on all seeds, limiting the size of gradients, or the paper's other way of updating the control variates. Until one of these works, SCAFFOLD here is code under repair, not a method to compare.

## Limits

- The settings of the new methods were chosen on London validation data with one seed and a small set of values. A wider search could change the order of methods that are this close together.
- Differences between the fine-tuned methods are mostly around 1%, the same size as the change between seeds. Three seeds are not enough to rank them firmly.
- Training seconds in the run records were measured while several runs shared one laptop, so they are not comparable between methods. The payload figures are worked out from the model size; nothing is really sent.
- Seed 42 ran on commit `223a2f2`. The run records of seeds 43 and 44 say "uncommitted changes": earlier result files were not yet committed, and for some of these runs the SCAFFOLD repair was in progress. The code of the other methods did not change.
- All other limits of EXP-005 apply (one region, one period, no weather inputs, simulated on one laptop).

## Report

No Drive report yet, and the Experiment Log has no row for EXP-007 (the ID is the next free one, not taken from the log).

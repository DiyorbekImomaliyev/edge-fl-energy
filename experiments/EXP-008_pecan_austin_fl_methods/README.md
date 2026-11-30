# EXP-008: six federated methods on 20 Austin homes, three seeds

## Objective

Compare FedAvg with five other federated methods on the same homes, period and settings as EXP-004: FedProx, FedAvgM, FedAdam, SCAFFOLD and FedPer (see `src/federated/strategies.py` for what each one does).

## Data

The 20 Pecan Street homes and the period of EXP-004 (Austin, April to September 2018, hourly, gaps of up to 24 hours filled from the week before, test period from 16 August 2018). Mean use is 1.83 kWh per hour. The licence does not allow sharing this data.

## Settings

Everything is as in EXP-004: 10 homes per round, 30 rounds, 5 local epochs, 3 fine-tuning epochs, the same LSTM. Each new method has one setting of its own, chosen on the London validation period only (`experiments/EXP-006_lcl_fl_methods/tuning/`); the test periods were not used to choose anything.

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
python scripts/prepare_pecan.py --input data/raw/pecan/15minute_data_austin/15minute_data_austin.csv --week-fill-hours 24 --out data/processed/pecan_austin_weekfill
python scripts/run_experiment.py --config configs/EXP-008_pecan_austin_fl_methods.yaml --seed 42   # and 43, 44
python scripts/run_experiment.py --config configs/EXP-008_pecan_austin_fl_methods.yaml --seed 42 --approaches scaffold,scaffold_finetuned   # and 43, 44
```

## Key metrics

Runs `20261130-102553` (seed 42), `20261130-110123` (seed 43), `20261130-120913` (seed 44). Test period, mean over the 20 homes, kWh per hour. Lower is better. "Then fine-tuning" means 3 more epochs on each home's own data. FedPer always ends with 3 epochs on each home's own last layer.

RMSE:

| Approach | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| Persistence | 0.7871 | 0.7871 | 0.7871 | 0.7871 |
| Local-only | 0.6764 | 0.6859 | 0.6828 | 0.6817 |
| Centralised (not private) | 0.6922 | 0.6983 | 0.6960 | 0.6955 |
| FedAvg | 0.7063 | 0.6960 | 0.7002 | 0.7008 |
| FedProx | 0.7026 | 0.7047 | 0.7069 | 0.7047 |
| FedAvgM | 0.7071 | 0.6955 | 0.6995 | 0.7007 |
| FedAdam | 0.6967 | 0.6947 | 0.6974 | 0.6963 |
| FedAvg then fine-tuning | 0.6653 | 0.6653 | 0.6657 | 0.6654 |
| FedProx then fine-tuning | 0.6721 | 0.6705 | 0.6678 | 0.6702 |
| FedAvgM then fine-tuning | 0.6645 | 0.6607 | 0.6619 | 0.6624 |
| FedAdam then fine-tuning | 0.6760 | 0.6699 | 0.6718 | 0.6726 |
| FedPer | 0.6667 | 0.6636 | 0.6633 | 0.6646 |

MAE:

| Approach | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| Persistence | 0.5293 | 0.5293 | 0.5293 | 0.5293 |
| Local-only | 0.4786 | 0.4856 | 0.4860 | 0.4834 |
| Centralised (not private) | 0.4885 | 0.4835 | 0.5114 | 0.4945 |
| FedAvg | 0.5013 | 0.4927 | 0.5011 | 0.4984 |
| FedProx | 0.5053 | 0.4995 | 0.5030 | 0.5026 |
| FedAvgM | 0.5052 | 0.4892 | 0.4965 | 0.4970 |
| FedAdam | 0.4984 | 0.4909 | 0.4995 | 0.4963 |
| FedAvg then fine-tuning | 0.4678 | 0.4689 | 0.4664 | 0.4677 |
| FedProx then fine-tuning | 0.4758 | 0.4735 | 0.4720 | 0.4738 |
| FedAvgM then fine-tuning | 0.4663 | 0.4640 | 0.4652 | 0.4651 |
| FedAdam then fine-tuning | 0.4842 | 0.4750 | 0.4791 | 0.4795 |
| FedPer | 0.4654 | 0.4654 | 0.4663 | 0.4657 |

- **FedAvgM then fine-tuning has the lowest mean RMSE** (0.6624), 2.8% lower than local-only. Against FedAvg then fine-tuning (0.6654) it is 0.1% lower, 0.7% lower and 0.6% lower with seeds 42, 43 and 44 (mean RMSE 0.5% lower). It is lower with every seed, but always by less than 1%.
- FedProx then fine-tuning: mean RMSE 0.6702, 0.7% higher than FedAvg then fine-tuning (1.0% higher, 0.8% higher and 0.3% higher by seed), and 1.7% lower than local-only.
- FedAdam then fine-tuning: mean RMSE 0.6726, 1.1% higher than FedAvg then fine-tuning (1.6% higher, 0.7% higher and 0.9% higher by seed), and 1.3% lower than local-only.
- FedPer: mean RMSE 0.6646, 0.1% lower than FedAvg then fine-tuning (0.2% higher, 0.2% lower and 0.4% lower by seed). Against local-only it is 1.4% lower, 3.2% lower and 2.8% lower by seed. It sends a little less (10.254 MiB against 10.329 MiB over all rounds), because the last layer stays on the client.
- **Without fine-tuning, every method's shared model is worse than local-only with every seed** (RMSE 1.3% to 4.5% higher). FedProx, FedAvgM and FedAdam do not fix what plain FedAvg lacks; the few local epochs at the end do.
- With fine-tuning, FedAvg, FedProx, FedAvgM and FedAdam all beat local-only on RMSE with every seed.
- The five approaches of EXP-004 give the same numbers here as there for the same seed, so the new code did not change them.

## SCAFFOLD: not a usable result

SCAFFOLD is left out of the tables because it did not train reliably. Its numbers come from separate runs with the corrected code (`20261130-122418` (seed 42), `20261130-123338` (seed 43), `20261130-123859` (seed 44)):

| Seed | SCAFFOLD RMSE | SCAFFOLD then fine-tuning RMSE |
|---|---|---|
| 42 | 1,624 | 1,546 |
| 43 | 32.0162 | 1.2425 |
| 44 | 9,773 | 9,696 |

- Errors far above persistence mean the shared model blew up during the federated rounds.
- What was tried: (1) the first version used Adam for the local steps and took the wrong control variate; it blew up everywhere. (2) With the right control variate and Adam it still blew up: Adam rescales gradients, so SCAFFOLD's fixed shift keeps pushing the weights. (3) With plain SGD local steps, as in the paper, it trained on the London validation period at step sizes 0.003, 0.01 and 0.03 (best: 0.03, RMSE 0.3136, still worse than FedAvg's 0.2830) and blew up at 0.1 and 0.3. On the test runs above, 0.03 blows up for most or all seeds.
- **The `scaffold` and `scaffold_finetuned` numbers inside the three main run records are from the earlier, wrong versions. Ignore them.**
- Not tried yet: a smaller step size on all seeds, limiting the size of gradients, or the paper's other way of updating the control variates. Until one of these works, SCAFFOLD here is code under repair, not a method to compare.

## Limits

- The settings of the new methods were chosen on London validation data with one seed and a small set of values. A wider search could change the order of methods that are this close together.
- Differences between the fine-tuned methods are mostly around 1%, the same size as the change between seeds. Three seeds are not enough to rank them firmly.
- Training seconds in the run records were measured while several runs shared one laptop, so they are not comparable between methods. The payload figures are worked out from the model size; nothing is really sent.
- Seed 42 ran on commit `223a2f2`. The run records of seeds 43 and 44 say "uncommitted changes": earlier result files were not yet committed, and for some of these runs the SCAFFOLD repair was in progress. The code of the other methods did not change.
- All other limits of EXP-004 apply (one region, one period, no weather inputs, simulated on one laptop).

## Report

No Drive report yet, and the Experiment Log has no row for EXP-008 (the ID is the next free one, not taken from the log).

# EXP-006: six federated methods on 100 London homes, three seeds

## Objective

Compare FedAvg with five other federated methods on the same homes, period and settings as EXP-002: FedProx, FedAvgM, FedAdam, SCAFFOLD and FedPer (see `src/federated/strategies.py` for what each one does).

## Data

The 100 Low Carbon London homes and the period of EXP-002 (flat-rate tariff, January to June 2013, hourly, test period from mid-May). Mean use is 0.47 kWh per hour.

## Settings

Everything is as in EXP-002: 10 homes per round, 30 rounds, 5 local epochs, 3 fine-tuning epochs, the same LSTM. Each new method has one setting of its own, chosen on the London validation period only (`experiments/EXP-006_lcl_fl_methods/tuning/`); the test periods were not used to choose anything.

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
python scripts/prepare_lcl.py --input data/raw/lcl/Partitioned_LCL_Data.zip
python scripts/run_experiment.py --config configs/EXP-006_lcl_fl_methods.yaml --seed 42   # and 43, 44
python scripts/run_experiment.py --config configs/EXP-006_lcl_fl_methods.yaml --seed 42 --approaches scaffold,scaffold_finetuned   # and 43, 44
```

## Key metrics

Runs `20261130-103553` (seed 42), `20261130-114558` (seed 43), `20261130-124631` (seed 44). Test period, mean over the 100 homes, kWh per hour. Lower is better. "Then fine-tuning" means 3 more epochs on each home's own data. FedPer always ends with 3 epochs on each home's own last layer.

RMSE:

| Approach | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| Persistence | 0.3352 | 0.3352 | 0.3352 | 0.3352 |
| Local-only | 0.2706 | 0.2691 | 0.2725 | 0.2707 |
| Centralised (not private) | 0.2731 | 0.2791 | 0.2738 | 0.2753 |
| FedAvg | 0.2811 | 0.2785 | 0.2854 | 0.2817 |
| FedProx | 0.2808 | 0.2806 | 0.2844 | 0.2820 |
| FedAvgM | 0.2839 | 0.2786 | 0.2925 | 0.2850 |
| FedAdam | 0.2795 | 0.2962 | 0.2795 | 0.2851 |
| FedAvg then fine-tuning | 0.2602 | 0.2613 | 0.2596 | 0.2604 |
| FedProx then fine-tuning | 0.2620 | 0.2641 | 0.2662 | 0.2641 |
| FedAvgM then fine-tuning | 0.2571 | 0.2604 | 0.2598 | 0.2591 |
| FedAdam then fine-tuning | 0.2647 | 0.2640 | 0.2645 | 0.2644 |
| FedPer | 0.2681 | 0.2682 | 0.2782 | 0.2715 |

MAE:

| Approach | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---|---|---|---|
| Persistence | 0.1785 | 0.1785 | 0.1785 | 0.1785 |
| Local-only | 0.1749 | 0.1713 | 0.1679 | 0.1714 |
| Centralised (not private) | 0.1551 | 0.1671 | 0.1586 | 0.1603 |
| FedAvg | 0.1743 | 0.1688 | 0.1841 | 0.1757 |
| FedProx | 0.1695 | 0.1777 | 0.1812 | 0.1762 |
| FedAvgM | 0.1709 | 0.1680 | 0.1998 | 0.1796 |
| FedAdam | 0.1662 | 0.2109 | 0.1719 | 0.1830 |
| FedAvg then fine-tuning | 0.1620 | 0.1623 | 0.1580 | 0.1608 |
| FedProx then fine-tuning | 0.1633 | 0.1650 | 0.1674 | 0.1652 |
| FedAvgM then fine-tuning | 0.1588 | 0.1605 | 0.1615 | 0.1603 |
| FedAdam then fine-tuning | 0.1664 | 0.1637 | 0.1666 | 0.1656 |
| FedPer | 0.1654 | 0.1637 | 0.1760 | 0.1684 |

- **FedAvgM then fine-tuning has the lowest mean RMSE** (0.2591), 4.3% lower than local-only. Against FedAvg then fine-tuning (0.2604) it is 1.2% lower, 0.3% lower and 0.1% higher with seeds 42, 43 and 44 (mean RMSE 0.5% lower). The sign changes between seeds, so the two are about equal here.
- FedProx then fine-tuning: mean RMSE 0.2641, 1.4% higher than FedAvg then fine-tuning (0.7% higher, 1.1% higher and 2.5% higher by seed), and 2.4% lower than local-only.
- FedAdam then fine-tuning: mean RMSE 0.2644, 1.6% higher than FedAvg then fine-tuning (1.7% higher, 1.0% higher and 1.9% higher by seed), and 2.3% lower than local-only.
- FedPer: mean RMSE 0.2715, 4.3% higher than FedAvg then fine-tuning (3.1% higher, 2.7% higher and 7.2% higher by seed). Against local-only it is 0.9% lower, 0.3% lower and 2.1% higher by seed. It sends a little less (10.254 MiB against 10.329 MiB over all rounds), because the last layer stays on the client.
- **Without fine-tuning, every method's shared model is worse than local-only with every seed** (RMSE 2.6% to 10.1% higher). FedProx, FedAvgM and FedAdam do not fix what plain FedAvg lacks; the few local epochs at the end do.
- With fine-tuning, FedAvg, FedProx, FedAvgM and FedAdam all beat local-only on RMSE with every seed.
- The five approaches of EXP-002 give the same numbers here as there for the same seed, so the new code did not change them.

## SCAFFOLD: not a usable result

SCAFFOLD is left out of the tables because it did not train reliably. Its numbers come from separate runs with the corrected code (`20261130-122531` (seed 42), `20261130-123455` (seed 43), `20261130-124047` (seed 44)):

| Seed | SCAFFOLD RMSE | SCAFFOLD then fine-tuning RMSE |
|---|---|---|
| 42 | 0.3032 | 0.3028 |
| 43 | 598 | 438 |
| 44 | 1,745 | 679 |

- Errors far above persistence mean the shared model blew up during the federated rounds.
- What was tried: (1) the first version used Adam for the local steps and took the wrong control variate; it blew up everywhere. (2) With the right control variate and Adam it still blew up: Adam rescales gradients, so SCAFFOLD's fixed shift keeps pushing the weights. (3) With plain SGD local steps, as in the paper, it trained on the London validation period at step sizes 0.003, 0.01 and 0.03 (best: 0.03, RMSE 0.3136, still worse than FedAvg's 0.2830) and blew up at 0.1 and 0.3. On the test runs above, 0.03 blows up for most or all seeds.
- **The `scaffold` and `scaffold_finetuned` numbers inside the three main run records are from the earlier, wrong versions. Ignore them.**
- Not tried yet: a smaller step size on all seeds, limiting the size of gradients, or the paper's other way of updating the control variates. Until one of these works, SCAFFOLD here is code under repair, not a method to compare.

## Limits

- The settings of the new methods were chosen on London validation data with one seed and a small set of values. A wider search could change the order of methods that are this close together.
- Differences between the fine-tuned methods are mostly around 1%, the same size as the change between seeds. Three seeds are not enough to rank them firmly.
- Training seconds in the run records were measured while several runs shared one laptop, so they are not comparable between methods. The payload figures are worked out from the model size; nothing is really sent.
- Seed 42 ran on commit `223a2f2`. The run records of seeds 43 and 44 say "uncommitted changes": earlier result files were not yet committed, and for some of these runs the SCAFFOLD repair was in progress. The code of the other methods did not change.
- All other limits of EXP-002 apply (one region, one period, no weather inputs, simulated on one laptop).

## Report

No Drive report yet, and the Experiment Log has no row for EXP-006 (the ID is the next free one, not taken from the log).

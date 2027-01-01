# Two-machine FedAvg smoke test

This runs a single, real TCP round with the project's small LSTM and sample-weighted FedAvg. Each client reads and trains on its own local series. The server gets only client labels, sample counts and model weights, not readings, timestamps or file paths. Model weights are **not** a formal privacy guarantee. This is a connectivity and aggregation test, not an accuracy or edge-device benchmark.

## Verify on one computer

From the repo after installing its normal requirements:

```sh
python scripts/two_machine_fedavg.py demo
```

This starts two separate client Python processes and uses actual loopback TCP, so it doesn't count as a two-physical-machine result. Expect status `passed`, two distinct client IDs and 51/70 training windows. The server independently checks the weighted average and confirms the global weights changed.

For two independently owned, authorized local hourly series:

```sh
python scripts/two_machine_fedavg.py demo --csv-a /path/to/a.csv --csv-b /path/to/b.csv --column load_kwh
```

Each CSV needs a `time` column with consecutive hourly timestamps and the chosen numeric load column in consistent units. Provide separate meters, not two pieces of one aggregate series presented as households. No household data is copied or uploaded by this command.

## Verify on two physical computers

Both must have this branch and dependencies. Use an existing authorized SSH connection; don't open the smoke-test port to your LAN or the internet. Set the same strong random `EDGE_FL_SMOKE_TOKEN` in each process's environment without committing it or pasting it into shared logs. On machine A, start the coordinator:

```sh
python scripts/two_machine_fedavg.py server --port 8765 --timeout 120
```

On machine B, in a separate terminal, use your usual SSH credentials:

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 USER@MACHINE_A
```

In two other shells, start the workers (with the same token in each shell). One worker uses A's loopback, the other B's tunnel:

```sh
# Machine A
python scripts/two_machine_fedavg.py client --id a
# Machine B
python scripts/two_machine_fedavg.py client --id b
```

For authorized real data, add `--csv /path/on/this/machine.csv --column load_kwh` on each worker. The final JSON from the coordinator reports the sample count per client and encoded model/update JSON bytes. These are application payload sizes, not the wire total, energy consumed, or a forecast-quality result. Record which two machines ran, the commit, synthetic vs real, and whether either device owned more than one process.

## Qatar data status

No downloadable, appropriately licensed multi-household hourly Qatar load dataset was verified. [KAHRAMAA's sector data](https://www.data.gov.qa/explore/dataset/total-electricity-consumption-by-sectors/) is monthly and aggregated. [Qatar University's public QUD data and metadata](https://github.com/YassineHimeur/QUD-dataset/blob/master/metadata.md) are lab appliance measurements, not a household panel; do not bundle them as residential demand. [Copernicus ERA5 hourly series](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries) provides Doha weather for a separate synthetic-demand experiment; describe that as Qatar weather with simulated load, not Qatar household validation. For real validation, obtain authorized, deidentified hourly/half-hourly readings across multiple separate meters. The existing Australian SGSC experiment is a real-load comparator, not a Qatar dataset.

## CSV and timing checks

With no `--column`, each worker detects a single `load_kwh` or `load` field. Specify the field explicitly if both are present. Verify matching units across meters before training. Use datetime strings and at least nine consecutive hourly readings per meter. The coordinator serves workers concurrently. Its positive, finite `--timeout` covers the entire round including local training. Start both workers before that deadline. An accepted update only confirms receipt. Check the coordinator's final status to verify aggregation.

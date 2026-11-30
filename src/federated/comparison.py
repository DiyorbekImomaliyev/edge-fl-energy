"""Compare FedAvg with the baselines it has to beat, on the same clients and test data.

Approaches, each scored on every client's own test set:
- persistence:       repeat the last known value (no training)
- local_only:        each client trains its own model on its own data
- centralised:       one model trained on all clients' data in one place (not private)
- fedavg:            one shared model trained with federated averaging
- fedavg_finetuned:  the shared model, then a few local epochs on each client
- fedavg_clustered:            FedAvg, then clients are grouped by their model updates and each
                               group continues FedAvg on its own (needs `federated.clustering`)
- fedavg_clustered_finetuned:  the group's model, then a few local epochs on each client

- fedprox, fedavgm, fedadam, scaffold:  other ways to train the one shared model (see
                               src/federated/strategies.py). Each also has a `_finetuned` form,
                               for example `fedprox_finetuned`.
- fedper:                      shared LSTM layers, and a last layer that each client keeps for itself

The clustered approaches and the last two lines only run when a config lists them under `approaches`.
Settings read from `federated`: `fedprox_mu` (default 0.01), `server_momentum` (FedAvgM, default 0.9),
`server_learning_rate` (FedAdam, default 0.01) and `scaffold_learning_rate` (default 0.1).

SCAFFOLD's local steps use plain SGD with `scaffold_learning_rate`; every other method uses Adam with
`model.learning_rate`. SCAFFOLD's correction is a fixed shift of each gradient, and Adam rescales
gradients, so with Adam the shift keeps pushing the weights and training blows up (measured).

For every federated method the result also has `<method>_train_seconds` (time spent in the federated
rounds on this machine) and `<method>_payload_mib` (weights sent down to and up from the clients over
all rounds, as 32-bit numbers, in MiB; nothing is really sent in this simulation).

A config can list fewer approaches under `approaches` to save time, for example while tuning.
"""
import copy
import time

import numpy as np
import torch

from src.data.features import CALENDAR_FEATURES, calendar_features
from src.data.loaders import load_clients_with_time
from src.data.windows import MinMaxScaler, split_windows
from src.evaluation.metrics import mae, mape, rmse
from src.federated.clustering import run_clustered_fedavg
from src.federated.fedavg import run_fedavg
from src.federated.strategies import HEAD_PREFIX, personal_model, run_fedadam, run_fedavgm, run_fedper, run_scaffold
from src.models.lstm import LSTMForecaster, mean_gradient, predict, train_epochs

APPROACHES = ("persistence", "local_only", "centralised", "fedavg", "fedavg_finetuned")
CLUSTERED_APPROACHES = ("fedavg_clustered", "fedavg_clustered_finetuned")
EXTRA_METHODS = ("fedprox", "fedavgm", "fedadam", "scaffold")   # each trains one shared model
EXTRA_APPROACHES = (*EXTRA_METHODS, *(f"{method}_finetuned" for method in EXTRA_METHODS), "fedper")


def evaluation_split(data_cfg: dict, length: int) -> tuple[int, float]:
    """Return how much of a series to use and which fraction of that part is scored.

    - `evaluate_on: test` (default): the whole series; the last `test_fraction` is scored.
    - `evaluate_on: validation`: the test period is cut off and never seen. The last
      `validation_fraction` of the whole series before the test period is scored instead.
      Use this to choose settings, so the test set stays untouched.
    """
    test_fraction = data_cfg["test_fraction"]
    mode = data_cfg.get("evaluate_on", "test")
    if mode == "test":
        return length, test_fraction
    if mode == "validation":
        validation_fraction = data_cfg["validation_fraction"]
        usable = int(length * (1 - test_fraction))
        return usable, validation_fraction / (1 - test_fraction)
    raise ValueError(f"evaluate_on must be 'test' or 'validation', not '{mode}'")


def prepare_clients(config: dict) -> dict[str, dict]:
    """Load every client's series, split it in time order, scale it per client and window it."""
    data_cfg = config["data"]
    lookback, horizon = data_cfg["lookback"], data_cfg.get("horizon", 1)
    use_calendar = bool(data_cfg.get("calendar_features", False))
    clients = {}
    loaded = load_clients_with_time(data_cfg, config["seed"], config["federated"]["num_clients"])
    for name, (series, times) in loaded.items():
        usable, fraction = evaluation_split(data_cfg, len(series))
        series, times = series[:usable], times[:usable]
        extra = calendar_features(times) if use_calendar else None

        raw = split_windows(series, lookback, horizon, fraction)
        scaler = MinMaxScaler(raw["train_values"])
        scaled = split_windows(scaler.scale(series), lookback, horizon, fraction, extra)
        clients[name] = {
            "x_train": scaled["x_train"],
            "y_train": scaled["y_train"],
            "x_test": scaled["x_test"],
            "y_test_raw": raw["y_test"],
            "last_value_raw": raw["x_test"][:, -1],  # the newest value the model is allowed to see
            "scaler": scaler,
        }
    return clients


def run_comparison(config: dict) -> dict:
    """Run the chosen approaches and return the mean of each metric over clients, in the data's own units."""
    model_cfg, fed_cfg = config["model"], config["federated"]
    if fed_cfg.get("strategy", "fedavg") != "fedavg":
        raise NotImplementedError(f"Strategy '{fed_cfg['strategy']}' is not available. Only fedavg is implemented.")
    approaches = tuple(config.get("approaches") or APPROACHES)
    unknown = set(approaches) - set(APPROACHES) - set(CLUSTERED_APPROACHES) - set(EXTRA_APPROACHES)
    if unknown:
        raise ValueError(f"Unknown approaches: {sorted(unknown)}")

    seed = config["seed"]
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    clients = prepare_clients(config)
    names = sorted(clients)

    def train_fn(model, inputs, targets, epochs):
        train_epochs(model, inputs, targets, epochs, model_cfg["learning_rate"], model_cfg["batch_size"], generator)

    # Every approach starts from the same initial weights.
    input_size = 1 + (CALENDAR_FEATURES if config["data"].get("calendar_features") else 0)
    initial_model = LSTMForecaster(model_cfg["hidden_size"], model_cfg["num_layers"], input_size)

    train_seconds = {}
    global_model = None
    if "fedavg" in approaches or "fedavg_finetuned" in approaches:
        global_model = copy.deepcopy(initial_model)
        started = time.perf_counter()
        run_fedavg(
            global_model, clients, fed_cfg["rounds"], fed_cfg["clients_per_round"], fed_cfg["local_epochs"], train_fn, rng
        )
        train_seconds["fedavg"] = time.perf_counter() - started

    central_model = None
    if "centralised" in approaches:
        # Every client's (already scaled) training windows pooled in one place.
        central_model = copy.deepcopy(initial_model)
        pooled_x = np.concatenate([clients[name]["x_train"] for name in names])
        pooled_y = np.concatenate([clients[name]["y_train"] for name in names])
        train_fn(central_model, pooled_x, pooled_y, config["baselines"]["central_epochs"])

    cluster_models, cluster_of = {}, {}
    if set(approaches) & set(CLUSTERED_APPROACHES):
        # Its own random streams, so adding this approach does not change the others' numbers.
        cluster_generator = torch.Generator().manual_seed(seed)
        cluster_cfg = fed_cfg["clustering"]

        def cluster_train_fn(model, inputs, targets, epochs):
            train_epochs(
                model, inputs, targets, epochs, model_cfg["learning_rate"], model_cfg["batch_size"], cluster_generator
            )

        cluster_models, cluster_of = run_clustered_fedavg(
            copy.deepcopy(initial_model),
            clients,
            fed_cfg["rounds"],
            fed_cfg["clients_per_round"],
            fed_cfg["local_epochs"],
            cluster_train_fn,
            np.random.default_rng(seed),
            cluster_cfg["after_rounds"],
            cluster_cfg["num_clusters"],
        )

    # The other federated methods. Each has its own random streams, started from the same seed, so
    # adding one does not change the other approaches' numbers and all pick the same clients per round.
    extra_models, extra_train_fns = {}, {}
    fedper_model, fedper_heads = None, {}
    for method in (*EXTRA_METHODS, "fedper"):
        if method not in approaches and f"{method}_finetuned" not in approaches:
            continue
        method_generator = torch.Generator().manual_seed(seed)

        def method_train_fn(model, inputs, targets, epochs, generator=method_generator, learning_rate=None, **options):
            rate = model_cfg["learning_rate"] if learning_rate is None else learning_rate
            train_epochs(model, inputs, targets, epochs, rate, model_cfg["batch_size"], generator, **options)

        extra_train_fns[method] = method_train_fn
        model = copy.deepcopy(initial_model)
        setup = (model, clients, fed_cfg["rounds"], fed_cfg["clients_per_round"], fed_cfg["local_epochs"])
        method_rng = np.random.default_rng(seed)
        started = time.perf_counter()
        if method == "fedprox":
            mu = fed_cfg.get("fedprox_mu", 0.01)

            def prox_train_fn(model, inputs, targets, epochs):
                method_train_fn(model, inputs, targets, epochs, proximal_mu=mu)

            run_fedavg(*setup, prox_train_fn, method_rng)
        elif method == "fedavgm":
            run_fedavgm(*setup, method_train_fn, method_rng, momentum=fed_cfg.get("server_momentum", 0.9))
        elif method == "fedadam":
            run_fedadam(
                *setup, method_train_fn, method_rng, server_learning_rate=fed_cfg.get("server_learning_rate", 0.01)
            )
        elif method == "scaffold":

            # Local steps use plain SGD, as in the paper: the correction does not work with Adam.
            sgd_rate = fed_cfg.get("scaffold_learning_rate", 0.1)

            def shifted_train_fn(model, inputs, targets, epochs, shift):
                method_train_fn(
                    model,
                    inputs,
                    targets,
                    epochs,
                    learning_rate=sgd_rate,
                    optimiser_name="sgd",
                    gradient_shift=[torch.as_tensor(part) for part in shift],
                )

            run_scaffold(*setup, shifted_train_fn, mean_gradient, method_rng)
        else:
            fedper_heads = run_fedper(*setup, method_train_fn, method_rng)
            fedper_model = model
        train_seconds[method] = time.perf_counter() - started
        extra_models[method] = model

    scores = {approach: {"mae": [], "rmse": [], "mape": []} for approach in approaches}
    for name in names:
        data = clients[name]
        truth = data["y_test_raw"]

        def forecast(model):
            return data["scaler"].unscale(predict(model, data["x_test"]))

        predictions = {}
        if "persistence" in approaches:
            predictions["persistence"] = data["last_value_raw"]
        if "local_only" in approaches:
            local_model = copy.deepcopy(initial_model)
            train_fn(local_model, data["x_train"], data["y_train"], config["baselines"]["local_epochs"])
            predictions["local_only"] = forecast(local_model)
        if "centralised" in approaches:
            predictions["centralised"] = forecast(central_model)
        if "fedavg" in approaches:
            predictions["fedavg"] = forecast(global_model)
        if "fedavg_finetuned" in approaches:
            tuned_model = copy.deepcopy(global_model)
            train_fn(tuned_model, data["x_train"], data["y_train"], fed_cfg["finetune_epochs"])
            predictions["fedavg_finetuned"] = forecast(tuned_model)
        if "fedavg_clustered" in approaches:
            predictions["fedavg_clustered"] = forecast(cluster_models[name])
        if "fedavg_clustered_finetuned" in approaches:
            tuned_cluster_model = copy.deepcopy(cluster_models[name])
            cluster_train_fn(tuned_cluster_model, data["x_train"], data["y_train"], fed_cfg["finetune_epochs"])
            predictions["fedavg_clustered_finetuned"] = forecast(tuned_cluster_model)

        for method in EXTRA_METHODS:
            if method in approaches:
                predictions[method] = forecast(extra_models[method])
            if f"{method}_finetuned" in approaches:
                tuned_extra_model = copy.deepcopy(extra_models[method])
                extra_train_fns[method](tuned_extra_model, data["x_train"], data["y_train"], fed_cfg["finetune_epochs"])
                predictions[f"{method}_finetuned"] = forecast(tuned_extra_model)
        if "fedper" in approaches:
            # Shared LSTM layers stay fixed; the client's own last layer gets a few more epochs,
            # so a client that was never chosen in a round also has a trained last layer.
            own_model = personal_model(fedper_model, fedper_heads[name])
            extra_train_fns["fedper"](
                own_model, data["x_train"], data["y_train"], fed_cfg["finetune_epochs"], head_only=True
            )
            predictions["fedper"] = forecast(own_model)

        for approach, predicted in predictions.items():
            scores[approach]["mae"].append(mae(truth, predicted))
            scores[approach]["rmse"].append(rmse(truth, predicted))
            scores[approach]["mape"].append(mape(truth, predicted))

    metrics = {"num_clients": len(clients), "test_size_per_client": int(len(clients[names[0]]["y_test_raw"]))}
    for approach in approaches:
        for metric, values in scores[approach].items():
            metrics[f"{approach}_{metric}"] = float(np.mean(values))
    weights = {name: tensor.numel() for name, tensor in initial_model.state_dict().items()}
    per_client_round = {method: 2 * sum(weights.values()) for method in ("fedavg", "fedprox", "fedavgm", "fedadam")}
    per_client_round["scaffold"] = 4 * sum(weights.values())   # the model and a control variate, each way
    per_client_round["fedper"] = 2 * sum(count for name, count in weights.items() if not name.startswith(HEAD_PREFIX))
    for method, seconds in train_seconds.items():
        sent = per_client_round[method] * fed_cfg["rounds"] * fed_cfg["clients_per_round"]
        metrics[f"{method}_train_seconds"] = round(seconds, 2)
        metrics[f"{method}_payload_mib"] = round(sent * 4 / 2**20, 3)
    if cluster_of:
        sizes = np.bincount(list(cluster_of.values()))
        metrics["cluster_sizes"] = "/".join(str(int(size)) for size in sizes)
    return metrics

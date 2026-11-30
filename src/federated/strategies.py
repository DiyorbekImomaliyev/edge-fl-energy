"""Federated methods other than plain FedAvg, run in one process like src/federated/fedavg.py.

- FedProx (Li et al. 2020): FedAvg, but each client's loss has an extra term that keeps its
  model close to the global model it received. Meant for clients whose data differ a lot.
  It needs no code here: it is `run_fedavg` with a training function that sets `proximal_mu`
  (see src/models/lstm.py and src/federated/comparison.py).
- FedAvgM (Hsu et al. 2019): FedAvg with momentum on the server. The server remembers the
  direction of earlier rounds and keeps moving that way, which smooths out rounds where the
  chosen clients happen to be unusual.
- FedAdam (Reddi et al. 2021): the server treats the average change of a round like a gradient
  and applies it with the Adam rule, so each weight gets its own step size.
- SCAFFOLD (Karimireddy et al. 2020): server and clients keep "control variates", estimates of
  the gradient over all clients and over one client. A client adds the difference to every
  local gradient, which cancels the pull towards its own data. It sends twice as much per round.
  The local steps must be plain SGD (see src/federated/comparison.py).
- FedPer (Arivazhagan et al. 2019): only the LSTM layers are shared and averaged. Each client
  keeps its own last (linear) layer and never sends it, so every client ends with a model
  that is partly its own.
"""
import copy

import numpy as np

from src.federated.fedavg import get_state, set_state, weighted_average

HEAD_PREFIX = "head."   # the last layer of LSTMForecaster; everything else is the shared body


def choose_clients(names: list[str], clients_per_round: int, rng: np.random.Generator) -> list[str]:
    """Pick the clients for one round, the same way `run_fedavg` does."""
    return sorted(rng.choice(names, size=clients_per_round, replace=False).tolist())


def check_clients_per_round(names: list[str], clients_per_round: int) -> None:
    if not 1 <= clients_per_round <= len(names):
        raise ValueError("clients_per_round must be between 1 and the number of clients")


def run_fedavgm(
    global_model,
    clients: dict[str, dict],
    rounds: int,
    clients_per_round: int,
    local_epochs: int,
    train_fn,
    rng: np.random.Generator,
    momentum: float = 0.9,
    server_learning_rate: float = 1.0,
) -> list[list[str]]:
    """Train `global_model` in place with FedAvgM and return the clients chosen in each round.

    Each round: change = average of the client models - global model;
    velocity = momentum * velocity + change; global model += server_learning_rate * velocity.
    With momentum 0 and server_learning_rate 1 this is exactly FedAvg.
    """
    names = sorted(clients)
    check_clients_per_round(names, clients_per_round)
    velocity = None
    history = []
    for _ in range(rounds):
        chosen = choose_clients(names, clients_per_round, rng)
        states, sizes = [], []
        for name in chosen:
            local_model = copy.deepcopy(global_model)
            data = clients[name]
            train_fn(local_model, data["x_train"], data["y_train"], local_epochs)
            states.append(get_state(local_model))
            sizes.append(len(data["y_train"]))
        current = get_state(global_model)
        average = weighted_average(states, sizes)
        change = {name: average[name] - current[name] for name in current}
        if velocity is None:
            velocity = change
        else:
            velocity = {name: momentum * velocity[name] + change[name] for name in current}
        set_state(global_model, {name: current[name] + server_learning_rate * velocity[name] for name in current})
        history.append(chosen)
    return history


def run_fedadam(
    global_model,
    clients: dict[str, dict],
    rounds: int,
    clients_per_round: int,
    local_epochs: int,
    train_fn,
    rng: np.random.Generator,
    server_learning_rate: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.99,
    tau: float = 1e-3,
) -> list[list[str]]:
    """Train `global_model` in place with FedAdam and return the clients chosen in each round.

    Each round: change = average of the client models - global model;
    m = beta1 * m + (1 - beta1) * change; v = beta2 * v + (1 - beta2) * change^2;
    global model += server_learning_rate * m / (sqrt(v) + tau). m starts at 0 and v at tau^2, as in the paper.
    """
    names = sorted(clients)
    check_clients_per_round(names, clients_per_round)
    start = get_state(global_model)
    first = {name: np.zeros_like(value) for name, value in start.items()}
    second = {name: np.full_like(value, tau**2) for name, value in start.items()}
    history = []
    for _ in range(rounds):
        chosen = choose_clients(names, clients_per_round, rng)
        states, sizes = [], []
        for name in chosen:
            local_model = copy.deepcopy(global_model)
            data = clients[name]
            train_fn(local_model, data["x_train"], data["y_train"], local_epochs)
            states.append(get_state(local_model))
            sizes.append(len(data["y_train"]))
        current = get_state(global_model)
        average = weighted_average(states, sizes)
        new_state = {}
        for name in current:
            change = average[name] - current[name]
            first[name] = beta1 * first[name] + (1 - beta1) * change
            second[name] = beta2 * second[name] + (1 - beta2) * change**2
            new_state[name] = current[name] + server_learning_rate * first[name] / (np.sqrt(second[name]) + tau)
        set_state(global_model, new_state)
        history.append(chosen)
    return history


def run_scaffold(
    global_model,
    clients: dict[str, dict],
    rounds: int,
    clients_per_round: int,
    local_epochs: int,
    shifted_train_fn,
    gradient_fn,
    rng: np.random.Generator,
) -> list[list[str]]:
    """Train `global_model` in place with SCAFFOLD and return the clients chosen in each round.

    `shifted_train_fn(model, inputs, targets, epochs, shift)` trains with `shift` added to every
    batch gradient. `gradient_fn(model, inputs, targets)` returns the gradient over all of a
    client's samples, one tensor per model weight.

    A chosen client trains with the shift (server variate - its own variate from the last time
    it was chosen). Its new variate is its gradient at the global model it received (option I in
    the paper, which does not depend on the local optimiser). The server averages the
    models as in FedAvg and moves its variate by (clients chosen / all clients) * the mean change
    of the chosen clients' variates. All variates start at zero, so the first round is plain FedAvg.
    """
    names = sorted(clients)
    check_clients_per_round(names, clients_per_round)
    server_variate = None
    client_variates = {}
    history = []
    for _ in range(rounds):
        chosen = choose_clients(names, clients_per_round, rng)
        states, sizes, variate_changes = [], [], []
        for name in chosen:
            local_model = copy.deepcopy(global_model)
            data = clients[name]
            new_variate = gradient_fn(local_model, data["x_train"], data["y_train"])
            if server_variate is None:
                server_variate = [np.zeros_like(part.numpy()) for part in new_variate]
            old_variate = client_variates.get(name, [np.zeros_like(part) for part in server_variate])
            new_variate = [part.numpy() for part in new_variate]
            shift = [server - own for server, own in zip(server_variate, old_variate)]
            shifted_train_fn(local_model, data["x_train"], data["y_train"], local_epochs, shift)
            states.append(get_state(local_model))
            sizes.append(len(data["y_train"]))
            variate_changes.append([new - old for new, old in zip(new_variate, old_variate)])
            client_variates[name] = new_variate
        set_state(global_model, weighted_average(states, sizes))
        share = len(chosen) / len(names)
        for index in range(len(server_variate)):
            server_variate[index] = server_variate[index] + share * np.mean([c[index] for c in variate_changes], axis=0)
        history.append(chosen)
    return history


def run_fedper(
    global_model,
    clients: dict[str, dict],
    rounds: int,
    clients_per_round: int,
    local_epochs: int,
    train_fn,
    rng: np.random.Generator,
) -> dict[str, dict[str, np.ndarray]]:
    """Train the shared body of `global_model` in place with FedPer and return each client's own head.

    A chosen client loads the shared body and its own head (the starting head the first time),
    trains the whole model, sends back the body only and keeps the head. The returned dict maps
    a client name to its head weights. Clients that were never chosen still have the starting head.
    """
    names = sorted(clients)
    check_clients_per_round(names, clients_per_round)
    start = get_state(global_model)
    heads = {name: {key: value.copy() for key, value in start.items() if key.startswith(HEAD_PREFIX)} for name in names}
    for _ in range(rounds):
        chosen = choose_clients(names, clients_per_round, rng)
        bodies, sizes = [], []
        for name in chosen:
            local_model = copy.deepcopy(global_model)
            set_state(local_model, get_state(global_model) | heads[name])
            data = clients[name]
            train_fn(local_model, data["x_train"], data["y_train"], local_epochs)
            state = get_state(local_model)
            heads[name] = {key: value for key, value in state.items() if key.startswith(HEAD_PREFIX)}
            bodies.append({key: value for key, value in state.items() if not key.startswith(HEAD_PREFIX)})
            sizes.append(len(data["y_train"]))
        set_state(global_model, get_state(global_model) | weighted_average(bodies, sizes))
    return heads


def personal_model(global_model, head: dict[str, np.ndarray]):
    """Return a copy of the shared model with one client's own head put in."""
    model = copy.deepcopy(global_model)
    set_state(model, get_state(global_model) | head)
    return model

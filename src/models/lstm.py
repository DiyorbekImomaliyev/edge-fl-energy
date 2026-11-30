"""LSTM forecaster: reads a window of past load values (and optional extra inputs) and predicts one future value."""
import numpy as np
import torch
from torch import nn


class LSTMForecaster(nn.Module):
    def __init__(self, hidden_size: int = 32, num_layers: int = 1, input_size: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """`windows` has shape (batch, lookback) or (batch, lookback, input_size). Returns shape (batch,)."""
        if windows.dim() == 2:
            windows = windows.unsqueeze(-1)
        output, _ = self.lstm(windows)
        return self.head(output[:, -1, :]).squeeze(-1)


def train_epochs(
    model: LSTMForecaster,
    inputs: np.ndarray,
    targets: np.ndarray,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    generator: torch.Generator,
    proximal_mu: float = 0.0,
    head_only: bool = False,
    gradient_shift: list[torch.Tensor] | None = None,
    optimiser_name: str = "adam",
) -> None:
    """Train `model` in place with mean squared error, using Adam (default) or plain SGD.

    - `proximal_mu` above 0 adds the FedProx penalty (mu / 2) * ||weights - starting weights||^2
      to the loss, which keeps the model close to the weights it had when this call began.
    - `head_only` trains the last (linear) layer only and leaves the LSTM layers as they are.
    - `gradient_shift` (one tensor per model weight) is added to every batch gradient before the
      optimiser step. SCAFFOLD uses it to correct a client's drift away from the other clients.
      Use it with `optimiser_name="sgd"`: Adam rescales every gradient, so a constant shift
      keeps pushing the weights at full speed and training blows up.
    """
    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(targets, dtype=torch.float32)
    trained = list(model.head.parameters()) if head_only else list(model.parameters())
    if optimiser_name not in ("adam", "sgd"):
        raise ValueError(f"optimiser_name must be 'adam' or 'sgd', not '{optimiser_name}'")
    optimiser_class = torch.optim.Adam if optimiser_name == "adam" else torch.optim.SGD
    optimiser = optimiser_class(trained, lr=learning_rate)
    start_weights = [weight.detach().clone() for weight in trained] if proximal_mu > 0 else None
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), batch_size):
            batch = order[start : start + batch_size]
            optimiser.zero_grad()
            loss = loss_fn(model(x[batch]), y[batch])
            if start_weights is not None:
                distance = sum(((weight - start) ** 2).sum() for weight, start in zip(trained, start_weights))
                loss = loss + 0.5 * proximal_mu * distance
            loss.backward()
            if gradient_shift is not None:
                for weight, shift in zip(trained, gradient_shift):
                    weight.grad.add_(shift)
            optimiser.step()


def predict(model: LSTMForecaster, inputs: np.ndarray) -> np.ndarray:
    """Return predictions as a numpy array."""
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(inputs, dtype=torch.float32)).numpy().astype(float)


def mean_gradient(model: LSTMForecaster, inputs: np.ndarray, targets: np.ndarray, batch_size: int = 1024) -> list[torch.Tensor]:
    """Return the gradient of the mean squared error over all the given samples, one tensor per model weight."""
    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(targets, dtype=torch.float32)
    loss_fn = nn.MSELoss(reduction="sum")
    model.train()
    model.zero_grad()
    for start in range(0, len(x), batch_size):
        loss_fn(model(x[start : start + batch_size]), y[start : start + batch_size]).backward()
    gradient = [weight.grad.detach().clone() / len(x) for weight in model.parameters()]
    model.zero_grad()
    return gradient

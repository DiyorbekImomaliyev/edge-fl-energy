"""One-round LSTM FedAvg smoke test using TCP and client-local data."""
from __future__ import annotations

import argparse
import hmac
import json
import math
import os
import secrets
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch

from src.data.loaders import synthetic_clients
from src.data.windows import MinMaxScaler, split_windows
from src.federated.fedavg import get_state, set_state, weighted_average
from src.models.lstm import LSTMForecaster, train_epochs

HOST = "127.0.0.1"
MAX_BYTES = 65_536
CLIENT_IDS = ("a", "b")


def pack(value: dict) -> bytes:
    raw = json.dumps(value, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(raw) > MAX_BYTES:
        raise ValueError("message too large")
    return raw


def read(stream) -> tuple[dict, int]:
    raw = stream.readline(MAX_BYTES + 1)
    if not raw or len(raw) > MAX_BYTES or not raw.endswith(b"\n"):
        raise ValueError("missing or oversized message")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data, len(raw)


def encode(state):
    return {name: value.tolist() for name, value in state.items()}


def decode(value, template):
    if not isinstance(value, dict) or set(value) != set(template):
        raise ValueError("unexpected model parameters")
    parsed = {name: np.asarray(value[name], dtype=part.dtype) for name, part in template.items()}
    if any(part.shape != template[name].shape or not np.isfinite(part).all() for name, part in parsed.items()):
        raise ValueError("wrong model shape or nonfinite weights")
    return parsed


class Round(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port: int, token: str):
        torch.manual_seed(72)
        self.initial = get_state(LSTMForecaster(hidden_size=4))
        self.token = token
        self.updates = {}
        self.lock = threading.Lock()
        self.complete = threading.Event()
        self.deadline = float("inf")
        super().__init__((HOST, port), Handler)

    def result(self):
        if set(self.updates) != set(CLIENT_IDS):
            raise RuntimeError("round timed out before both client updates arrived")
        first, second = [self.updates[key] for key in CLIENT_IDS]
        n1, s1, rx1, tx1 = first
        n2, s2, rx2, tx2 = second
        actual = weighted_average([s1, s2], [n1, n2])
        for name, value in actual.items():
            expected = (s1[name].astype(float) * n1 + s2[name].astype(float) * n2) / (n1 + n2)
            np.testing.assert_allclose(value, expected, rtol=1e-6, atol=1e-7)
        if not any(np.any(actual[key] != self.initial[key]) for key in actual):
            raise RuntimeError("aggregation did not change the global weights")
        return {
            "status": "passed", "rounds": 1, "clients": list(CLIENT_IDS),
            "samples": {"a": n1, "b": n2},
            "model_download_json_bytes": tx1 + tx2,
            "upload_json_bytes": rx1 + rx2,
        }


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(8)
        try:
            hello, _ = read(self.rfile)
            key, supplied = hello.get("client"), hello.get("token")
            if not isinstance(supplied, str) or not hmac.compare_digest(
                supplied.encode(), self.server.token.encode()
            ):
                raise ValueError("authentication failed")
            if not isinstance(key, str) or key not in CLIENT_IDS:
                raise ValueError("unknown or duplicate client")
            with self.server.lock:
                if key in self.server.updates:
                    raise ValueError("duplicate client")
            outgoing = pack({"weights": encode(self.server.initial)})
            self.wfile.write(outgoing)
            self.request.settimeout(max(0.001, self.server.deadline - time.monotonic()))
            body, received = read(self.rfile)
            if set(body) != {"count", "weights"}:
                raise ValueError("only model weights and sample count are accepted")
            count = body["count"]
            if type(count) is not int or not 1 <= count <= 10_000_000:
                raise ValueError("invalid training sample count")
            state = decode(body["weights"], self.server.initial)
            with self.server.lock:
                if key in self.server.updates or time.monotonic() >= self.server.deadline:
                    raise ValueError("duplicate or late update")
                self.server.updates[key] = (count, state, received, len(outgoing))
                if len(self.server.updates) == len(CLIENT_IDS):
                    self.server.complete.set()
            self.wfile.write(pack({"status": "accepted", "client": key}))
        except (ValueError, TypeError, OverflowError, OSError) as error:
            # Do not put user-provided values or tokens in logs or error bodies.
            try:
                self.wfile.write(pack({"error": "client message rejected"}))
            except OSError:
                pass
            print(f"Rejected connection ({type(error).__name__})", file=sys.stderr)


def serve(round_server, timeout):
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    round_server.deadline = time.monotonic() + timeout
    while not round_server.complete.is_set():
        remaining = round_server.deadline - time.monotonic()
        if remaining <= 0:
            break
        round_server.timeout = min(0.1, remaining)
        round_server.handle_request()
    return round_server.result()


def client_series(key, csv_path, column):
    if not csv_path:
        index = CLIENT_IDS.index(key)
        # Vary the lengths so the test exercises weighted rather than equal averaging.
        return synthetic_clients(seed=42, num_clients=2, days=5)[f"client_{index:02d}"][: 72 + 24 * index]
    headers = pd.read_csv(csv_path, nrows=0).columns
    if column is None:
        candidates = headers.intersection(["load_kwh", "load"])
        if len(candidates) != 1:
            raise ValueError("specify --column to select one load column")
        column = candidates[0]
    if column == "time" or not {"time", column}.issubset(headers):
        raise ValueError("CSV needs time and a separate load column")
    frame = pd.read_csv(csv_path, usecols=["time", column])
    if pd.api.types.is_numeric_dtype(frame["time"]):
        raise ValueError("CSV time must contain datetime strings")
    times = pd.to_datetime(frame["time"], utc=True, errors="raise")
    if times.isna().any() or not (times.diff().iloc[1:] == pd.Timedelta(hours=1)).all():
        raise ValueError("CSV must contain consecutive, ascending hourly time values")
    values = frame[column].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("CSV load readings must be finite")
    return values


def client(port, token, key, csv_path=None, column=None):
    split = split_windows(client_series(key, csv_path, column), 6, 1, 0.2)
    scale = MinMaxScaler(split["train_values"])
    model = LSTMForecaster(hidden_size=4)
    with socket.create_connection((HOST, port), timeout=15) as connection, connection.makefile("rwb") as stream:
        stream.write(pack({"client": key, "token": token}))
        stream.flush()
        reply, _ = read(stream)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        set_state(model, decode(reply["weights"], get_state(model)))
        train_epochs(
            model, scale.scale(split["x_train"]), scale.scale(split["y_train"]),
            1, 0.01, 16, torch.Generator().manual_seed(100 + CLIENT_IDS.index(key)),
        )
        stream.write(pack({"count": len(split["y_train"]), "weights": encode(get_state(model))}))
        stream.flush()
        acknowledgement, _ = read(stream)
        if acknowledgement != {"status": "accepted", "client": key}:
            raise RuntimeError("server did not accept update")
    return {"status": "accepted", "client": key, "synthetic": csv_path is None}


def demo(csv_a=None, csv_b=None, column=None):
    paths = {"a": csv_a, "b": csv_b}
    if (csv_a is None) != (csv_b is None) or (csv_a and csv_a.samefile(csv_b)):
        raise ValueError("choose two distinct local CSV files, or neither for synthetic mode")
    token = secrets.token_hex(24)
    with Round(0, token) as server:
        outcome = []
        def receive():
            try:
                outcome.append(serve(server, 30))
            except Exception as error:
                outcome.append(error)
        thread = threading.Thread(target=receive, daemon=True)
        thread.start()
        env = dict(os.environ, EDGE_FL_SMOKE_TOKEN=token)
        children = []
        try:
            for key in CLIENT_IDS:
                command = [sys.executable, "-B", __file__, "client", "--port", str(server.server_address[1]), "--id", key]
                if paths[key]:
                    command += ["--csv", str(paths[key])]
                    if column is not None:
                        command += ["--column", column]
                children.append(subprocess.Popen(
                    command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ))
            for child in children:
                stdout, stderr = child.communicate(timeout=30)
                if child.returncode:
                    raise RuntimeError(stderr or stdout)
            thread.join(timeout=31)
            if not outcome or isinstance(outcome[0], Exception):
                raise RuntimeError(f"round did not finish: {outcome}")
            return {**outcome[0], "mode": "loopback", "synthetic": csv_a is None}
        finally:
            server.complete.set()
            thread.join(timeout=1)
            for child in children:
                if child.poll() is None:
                    child.kill()
                    child.communicate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roles = parser.add_subparsers(dest="role", required=True)
    server = roles.add_parser("server")
    server.add_argument("--port", type=int, default=8765)
    server.add_argument("--timeout", type=float, default=120)
    worker = roles.add_parser("client")
    worker.add_argument("--port", type=int, default=8765)
    worker.add_argument("--id", required=True, choices=CLIENT_IDS)
    worker.add_argument("--csv", type=Path, help="local hourly CSV; never sent to the server")
    worker.add_argument("--column", help="default: auto-detect load_kwh or load")
    local = roles.add_parser("demo")
    local.add_argument("--csv-a", type=Path)
    local.add_argument("--csv-b", type=Path)
    local.add_argument("--column", help="default: auto-detect load_kwh or load")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.role == "demo":
        print(json.dumps(demo(args.csv_a, args.csv_b, args.column)))
        return
    token = os.environ.get("EDGE_FL_SMOKE_TOKEN", "")
    if len(token) < 24:
        parser.error("set EDGE_FL_SMOKE_TOKEN to a shared random token of at least 24 characters")
    if args.role == "client":
        print(json.dumps(client(args.port, token, args.id, args.csv, args.column)))
        return
    with Round(args.port, token) as server:
        print(f"Listening on {HOST}:{server.server_address[1]}", file=sys.stderr, flush=True)
        print(json.dumps(serve(server, args.timeout)))


if __name__ == "__main__":
    main()

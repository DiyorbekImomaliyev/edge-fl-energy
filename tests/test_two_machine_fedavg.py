"""Regression checks for the two-client TCP smoke test."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_two_clients_exchange_and_average_model_over_tcp():
    pytest.importorskip("torch")
    completed = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/two_machine_fedavg.py"), "demo"],
        cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"),
        capture_output=True, text=True, check=True, timeout=75,
    )
    result = json.loads(completed.stdout)
    assert result["status"] == "passed"
    assert result["mode"] == "loopback"
    assert result["synthetic"] is True
    assert result["clients"] == ["a", "b"]
    assert result["samples"] == {"a": 51, "b": 70}
    assert result["model_download_json_bytes"] > 0
    assert result["upload_json_bytes"] > 0


@pytest.fixture
def smoke():
    pytest.importorskip("torch")
    from scripts import two_machine_fedavg
    return two_machine_fedavg


@pytest.mark.parametrize("column", ["load", "load_kwh"])
def test_household_headers(smoke, tmp_path, column):
    path = tmp_path / "meter.csv"
    path.write_text(f"time,{column}\n2023-01-01 00:00,1\n2023-01-01 01:00,2\n")
    assert smoke.client_series("a", path, None).tolist() == [1, 2]


def test_ambiguous_and_missing_hours(smoke, tmp_path):
    path = tmp_path / "meter.csv"
    path.write_text("time,load,load_kwh\n2023-01-01 00:00,1,2\n2023-01-01 02:00,2,3\n")
    with pytest.raises(ValueError, match="--column"):
        smoke.client_series("a", path, None)
    with pytest.raises(ValueError, match="consecutive"):
        smoke.client_series("a", path, "load_kwh")


def test_slow_worker_does_not_block_peer(smoke):
    import socket
    from concurrent.futures import ThreadPoolExecutor

    token = "test" * 8
    with smoke.Round(0, token) as server, ThreadPoolExecutor(1) as pool:
        result = pool.submit(smoke.serve, server, 4)
        def connect(key):
            sock = socket.create_connection(server.server_address, timeout=2)
            stream = sock.makefile("rwb")
            sock.close()
            stream.write(smoke.pack({"client": key, "token": token}))
            stream.flush()
            return stream

        with connect("a") as slow:
            weights = smoke.read(slow)[0]["weights"]
            with connect("b") as peer:
                assert smoke.read(peer)[0]["weights"] == weights
                weights[next(iter(weights))][0][0] += 0.1
                for stream, count in [(peer, 2), (slow, 1)]:
                    stream.write(smoke.pack({"weights": weights, "count": count}))
                    stream.flush()
                    assert smoke.read(stream)[0]["status"] == "accepted"
        assert result.result()["samples"] == {"a": 1, "b": 2}

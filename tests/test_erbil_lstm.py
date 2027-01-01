import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.erbil_lstm import TEST, LAGS, fit, windows


def sample():
    return np.random.default_rng(8).normal(size=(3, TEST + 80))


def test_erbil_holdout():
    y = sample()
    a, b, m, s = windows(y)
    y[:, -TEST:] += 100
    c, d, p, q = windows(y)
    assert a.shape == (3, 80 - LAGS, LAGS + 1)
    assert torch.equal(a, c) and torch.equal(b[:, 0], d[:, 0])
    assert not torch.equal(b[:, 1], d[:, 1])
    np.testing.assert_array_equal(m, p)
    np.testing.assert_array_equal(s, q)


def test_synchronous_average_and_payload():
    a, b, *_ = windows(sample())
    pooled = fit(a, b, 42, "pooled", steps=4)[0]
    sync, _, full = fit(a, b, 42, 4, steps=4)
    sparse, _, small = fit(a, b, 42, 1, steps=4)
    np.testing.assert_allclose(pooled, sync, atol=1e-5)
    assert full == 4 * small and small == 2 * 3 * 117 * 4
    assert np.max(abs(sparse - sync)) > 1e-6
    with pytest.raises(ValueError):
        fit(a, b, 42, 3, steps=4)

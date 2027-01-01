import numpy as np

from scripts.erbil_daily import TEST, fit, prepare


def test_future_readings_cannot_change_fit_or_first_prediction_inputs():
    y = np.random.default_rng(8).normal(size=(3, 500))
    before = prepare(y)
    y[:, -TEST:] += 100
    after = prepare(y)
    for i in (0, 1, 3, 4):
        np.testing.assert_array_equal(before[i], after[i])
    np.testing.assert_array_equal(before[2][:, 0], after[2][:, 0])
    assert not np.array_equal(before[2][:, 1], after[2][:, 1])


def test_single_step_fedavg_matches_pooled_gradient():
    g, h, *_ = prepare(np.random.default_rng(3).normal(size=(5, 550)))
    expected = fit(g.mean(0), h.mean(0), 1)
    for model in fit(g, h, 1, True):
        np.testing.assert_allclose(model, expected, atol=1e-10)

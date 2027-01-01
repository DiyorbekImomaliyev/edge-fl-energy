import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
from scripts.qatar_monthly import DATES, SECTORS, prepare


@pytest.fixture
def rows():
    return pd.concat([pd.DataFrame(dict(year=DATES.year, month=DATES.month_name(),
                                        sector=name, value=np.arange(1, 73) * 1000000))
                      for name in SECTORS], ignore_index=True)


def test_chronological_split(rows):
    before = prepare(rows.sample(frac=1, random_state=1))
    rows.loc[rows.year == 2025, "value"] *= 10
    after = prepare(rows)
    for name in SECTORS:
        a, b = before[name], after[name]
        assert a["scale"] == b["scale"] == 30.5
        assert a["x_train"].shape == (48, 12)
        for key in ("x_train", "y_train"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a["x_test"][0], np.arange(49, 61))
        np.testing.assert_array_equal(a["actual"], np.arange(61, 73))
        np.testing.assert_array_equal(a["x_test"][:, -1], np.arange(60, 72))


def test_missing_duplicate_or_negative(rows):
    for bad in (rows.iloc[1:], pd.concat([rows, rows.iloc[:1]]), rows.assign(value=-1)):
        with pytest.raises(ValueError):
            prepare(bad)

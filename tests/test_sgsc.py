import io

import numpy as np
import pandas as pd
import pytest

from src.data.sgsc import half_hourly_use, hourly_homes, monthly_counts, open_raw, read_chunks

HEADER = "CUSTOMER_ID,READING_DATETIME, CALENDAR_KEY, EVENT_KEY, GENERAL_SUPPLY_KWH, CONTROLLED_LOAD_KWH, GROSS_GENERATION_KWH, NET_GENERATION_KWH, OTHER_KWH\n"


def rows(home: int, half_hours: int, general: float, controlled: float = 0, skip: tuple[int, ...] = ()) -> str:
    times = pd.date_range("2013-01-01", periods=half_hours, freq="30min")
    return "".join(
        f"{home},{time:%Y-%m-%d %H:%M:%S},1,0,{general},{controlled},9,9,0\n"
        for index, time in enumerate(times)
        if index not in skip
    )


@pytest.fixture
def raw_text():
    text = HEADER
    text += rows(11, 96, 0.5)                                 # general supply only
    text += rows(22, 96, 0.5, controlled=0.25)                # controlled load is added; generation is ignored
    text += rows(33, 96, 0.5, skip=(20,))                     # one missing hour: filled
    text += rows(44, 96, 0.5, skip=tuple(range(10, 30)))      # ten missing hours: dropped
    text += rows(55, 96, 0.0)                                 # always zero: dropped
    return text


def stream(text: str):
    return io.BytesIO(text.encode())


def test_read_chunks_takes_columns_by_position_in_small_pieces(raw_text):
    chunks = list(read_chunks(stream(raw_text), chunk_rows=100))
    assert len(chunks) > 1
    first = chunks[0]
    assert list(first.columns) == ["home", "time", "general_kwh", "controlled_kwh"]
    assert first["time"].iloc[1] == pd.Timestamp("2013-01-01 00:30")


def test_half_hourly_use_and_hourly_homes_keep_only_complete_homes(raw_text):
    half_hourly = half_hourly_use(stream(raw_text), "2013-01-01", "2013-01-03", chunk_rows=100)
    assert sorted(half_hourly) == [11, 22, 33, 44, 55]
    assert len(half_hourly[11]) == 96
    homes, left_out = hourly_homes(half_hourly, "2013-01-01")
    assert sorted(homes) == ["11", "22", "33"]
    assert homes["11"].to_numpy() == pytest.approx(np.full(48, 1.0))
    assert homes["22"].to_numpy() == pytest.approx(np.full(48, 1.5))
    assert homes["33"].iloc[10] == pytest.approx(1.0)     # the hour with a missing reading was interpolated
    assert homes["11"].index[0] == pd.Timestamp("2013-01-01 00:00")
    assert left_out == {"hours still missing": 1, "mostly zero": 1, "negative readings": 0}


def test_half_hourly_use_ignores_readings_outside_the_period(raw_text):
    half_hourly = half_hourly_use(stream(raw_text), "2013-01-02", "2013-01-03")
    assert len(half_hourly[11]) == 48
    assert not np.isnan(half_hourly[11]).any()


def test_monthly_counts_adds_up_across_pieces(raw_text):
    counts = monthly_counts(stream(raw_text), chunk_rows=100)
    assert list(counts.columns) == ["2013-01"]
    assert counts.loc[11, "2013-01"] == 96
    assert counts.loc[44, "2013-01"] == 76


def test_open_raw_reads_a_plain_csv_file(tmp_path, raw_text):
    path = tmp_path / "readings.csv"
    path.write_text(raw_text)
    with open_raw(path) as handle:
        assert sum(len(chunk) for chunk in read_chunks(handle)) == 96 * 5 - 21

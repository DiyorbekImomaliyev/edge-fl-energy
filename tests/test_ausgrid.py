import numpy as np
import pandas as pd
import pytest

from src.data.ausgrid import hourly_homes, read_ausgrid_csv, read_raw

SLOTS = [f"{(i // 2) % 24}:{'30' if i % 2 else '00'}" for i in range(1, 49)]  # 0:30, 1:00, ... 23:30, 0:00
HEADER = "Customer,Generator Capacity,Postcode,Consumption Category,date," + ",".join(SLOTS)


def day_row(home: int, category: str, date: str, value: float, blank: tuple[int, ...] = ()) -> str:
    values = ["" if slot in blank else str(value) for slot in range(48)]
    return f"{home},1.5,2000,{category},{date}," + ",".join(values)


def write_file(path, rows: list[str], row_quality: bool = False) -> None:
    title = '"Solar home electricity data - please read the notes",' + "," * 51
    header = HEADER + (",Row Quality" if row_quality else "")
    ending = "," if row_quality else ""
    path.write_text("\n".join([title, header, *[row + ending for row in rows]]) + "\n")


@pytest.fixture
def raw_file(tmp_path):
    rows = []
    for date in ("1-Jul-10", "2-Jul-10"):
        rows.append(day_row(1, "GC", date, 0.5))                       # general consumption only
        rows.append(day_row(1, "GG", date, 9.0))                       # solar: must be ignored
        rows.append(day_row(2, "GC", date, 0.5))
        rows.append(day_row(2, "CL", date, 0.25))                      # controlled load is added
        rows.append(day_row(3, "GC", date, 0.5, blank=(20,)))          # one missing hour: filled
        rows.append(day_row(4, "GC", date, 0.5, blank=tuple(range(10, 30))))  # ten missing hours: dropped
    path = tmp_path / "Solar home 2010-2011.csv"
    write_file(path, rows)
    return path


def test_read_ausgrid_csv_gives_half_hour_rows_without_solar(raw_file):
    frame = read_ausgrid_csv(raw_file)
    assert list(frame.columns) == ["home", "category", "time", "kwh"]
    assert set(frame["category"]) == {"GC", "CL"}
    home = frame[(frame["home"] == "1")].sort_values("time")
    assert len(home) == 96
    assert home["time"].iloc[0] == pd.Timestamp("2010-07-01 00:00")   # column 0:30 is the half hour from 0:00
    assert home["time"].iloc[-1] == pd.Timestamp("2010-07-02 23:30")  # column 0:00 is 23:30 to midnight


def test_read_ausgrid_csv_reads_day_first_dates_and_the_row_quality_column(tmp_path):
    path = tmp_path / "Solar home 2011-2012.csv"
    write_file(path, [day_row(1, "GC", "1/07/2011", 0.5), day_row(1, "GC", "12/07/2011", 0.5)], row_quality=True)
    frame = read_ausgrid_csv(path)
    assert sorted(frame["time"].dt.normalize().unique()) == [pd.Timestamp("2011-07-01"), pd.Timestamp("2011-07-12")]
    assert frame["kwh"].to_numpy() == pytest.approx(np.full(96, 0.5))


def test_read_ausgrid_csv_keeps_only_days_inside_the_period(raw_file):
    frame = read_ausgrid_csv(raw_file, start="2010-07-02", end="2010-07-03")
    assert frame["time"].min() == pd.Timestamp("2010-07-02 00:00")
    assert frame["time"].max() == pd.Timestamp("2010-07-02 23:30")


def test_hourly_homes_adds_controlled_load_and_keeps_only_complete_homes(raw_file):
    homes, dropped = hourly_homes(read_ausgrid_csv(raw_file), "2010-07-01", "2010-07-03")
    assert sorted(homes) == ["1", "2", "3"]
    assert len(homes["1"]) == 48
    assert homes["1"].to_numpy() == pytest.approx(np.full(48, 1.0))   # two half hours of 0.5 kWh
    assert homes["2"].to_numpy() == pytest.approx(np.full(48, 1.5))   # plus two of 0.25 kWh
    assert homes["3"].iloc[10] == pytest.approx(1.0)                  # the hour with a missing reading was interpolated
    assert "missing" in dropped["4"]


def test_hourly_homes_without_gap_filling_drops_the_home_with_a_missing_reading(raw_file):
    homes, _ = hourly_homes(read_ausgrid_csv(raw_file), "2010-07-01", "2010-07-03", max_gap_hours=0)
    assert sorted(homes) == ["1", "2"]


def test_read_raw_reads_every_yearly_file_in_a_folder(raw_file):
    write_file(raw_file.parent / "Solar home 2011-2012.csv", [day_row(9, "GC", "1/07/2011", 0.5)], row_quality=True)
    (raw_file.parent / "README.md").write_text("not data\n")
    frame = read_raw(raw_file.parent)
    assert frame["home"].nunique() == 5

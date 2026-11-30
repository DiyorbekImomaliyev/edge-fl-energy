"""Prepare the Ausgrid solar home data: one hourly CSV file per household.

Source: "Solar home electricity data", Ausgrid (the grid operator for Sydney and nearby
areas, New South Wales, Australia), released in 2014 under Creative Commons Attribution
3.0 Australia. 300 homes with rooftop solar, 1 July 2010 to 30 June 2013, every half hour.

Each raw row is one home, one meter channel and one day, with 48 half-hour values in kWh:
- `GC` general consumption: the electricity the home used, without the controlled load.
- `CL` controlled load: off-peak supply, mostly electric water heaters. About 139 homes have it.
- `GG` gross generation: what the solar panels produced. It is metered separately, so it
  is NOT taken out of GC and is not needed to get the household use.

Household use = GC + CL. The column `0:30` is the half hour from 0:00 to 0:30, and the last
column `0:00` is 23:30 to midnight. Every day has 48 columns, also on the two days a year
when the clocks change, so times are clock times as written in the file.
"""
from pathlib import Path

import pandas as pd

USE_CATEGORIES = ("GC", "CL")
FIRST_VALUE_COLUMN = 5   # after Customer, Generator Capacity, Postcode, Consumption Category, date
HALF_HOURS = 48


def read_ausgrid_csv(source, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Read one raw yearly file into the columns home, category, time, kwh (one row per half hour).

    The first line of the file is a title, the second the header. Dates are written as
    `1-Jul-10` in the 2010-2011 file and `1/07/2011` (day first) in the later ones. `time` is
    the start of the half hour. Solar generation rows are left out. Rows outside [start, end)
    are dropped before reshaping, which keeps memory use low.
    """
    frame = pd.read_csv(source, skiprows=1)
    frame = frame[frame["Consumption Category"].isin(USE_CATEGORIES)]
    dates = pd.to_datetime(frame["date"], format="%d-%b-%y", errors="coerce")
    dates = dates.fillna(pd.to_datetime(frame["date"], format="%d/%m/%Y", errors="coerce"))
    keep = dates.notna()
    if start is not None:
        keep &= dates >= pd.Timestamp(start).normalize()
    if end is not None:
        keep &= dates < pd.Timestamp(end)
    frame, dates = frame[keep], dates[keep]

    value_columns = list(frame.columns[FIRST_VALUE_COLUMN:FIRST_VALUE_COLUMN + HALF_HOURS])
    wide = frame[value_columns].apply(pd.to_numeric, errors="coerce")
    wide.columns = range(HALF_HOURS)
    wide.insert(0, "home", frame["Customer"].astype(str).to_numpy())
    wide.insert(1, "category", frame["Consumption Category"].to_numpy())
    wide.insert(2, "day", dates.to_numpy())
    long = wide.melt(id_vars=["home", "category", "day"], var_name="slot", value_name="kwh")
    long["time"] = long["day"] + pd.to_timedelta(long["slot"].astype(int) * 30, unit="min")
    return long[["home", "category", "time", "kwh"]]


def hourly_homes(
    frame: pd.DataFrame,
    start: str,
    end: str,
    max_gap_hours: int = 2,
) -> tuple[dict[str, pd.Series], dict[str, str]]:
    """Return one complete hourly series (kWh) per home for [start, end), and why homes were left out.

    - A half hour's use is general consumption plus controlled load. A home with no
      controlled load meter just has its general consumption.
    - An hour is the sum of its two half hours. If either is missing, the hour is missing.
    - Gaps of up to `max_gap_hours` hours are filled by straight-line interpolation.
    - A home that still has a missing hour is left out, so every home has the same hours.
    """
    start_time, end_time = pd.Timestamp(start), pd.Timestamp(end)
    hours = pd.date_range(start_time, end_time, freq="h", inclusive="left")
    rows = frame[(frame["time"] >= start_time) & (frame["time"] < end_time)]

    homes, dropped = {}, {}
    for home, group in rows.groupby("home", sort=True):
        general = group[group["category"] == "GC"].drop_duplicates("time").set_index("time")["kwh"]
        if general.empty:
            dropped[home] = "no general consumption readings"
            continue
        controlled = group[group["category"] == "CL"].drop_duplicates("time").set_index("time")["kwh"]
        use = general.add(controlled.reindex(general.index).fillna(0))
        hourly = use.resample("h").sum(min_count=2).reindex(hours)
        if max_gap_hours > 0:
            hourly = hourly.interpolate(limit=max_gap_hours, limit_area="inside")
        if hourly.notna().all():
            homes[home] = hourly
        else:
            dropped[home] = f"{int(hourly.isna().sum())} hours still missing after gap filling"
    return homes, dropped


def read_raw(source: Path, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Read one raw yearly file, or every `Solar home 20*.csv` file in a folder."""
    paths = sorted(source.glob("Solar home 20*.csv")) if source.is_dir() else [source]
    if not paths:
        raise ValueError(f"No 'Solar home 20*.csv' files found in {source}")
    return pd.concat([read_ausgrid_csv(path, start, end) for path in paths], ignore_index=True)

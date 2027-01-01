"""Prepare the Smart-Grid Smart-City (SGSC) customer trial data: one hourly CSV file per household.

Source: "Smart-Grid Smart-City Customer Trial Data", Australian Government (data.gov.au),
Creative Commons Attribution 3.0 Australia. Half-hourly smart meter readings for several
thousand homes in New South Wales (Sydney, Newcastle and nearby), 2010 to 2014.

The readings come as one 7-Zip file (1.7 GB) holding one CSV file of 17.7 GB with one row per
home and half hour: `CUSTOMER_ID, READING_DATETIME, ..., GENERAL_SUPPLY_KWH,
CONTROLLED_LOAD_KWH, GROSS_GENERATION_KWH, NET_GENERATION_KWH, OTHER_KWH`. The file is too big
to load, so it is read as a stream, piece by piece, and never unpacked to disk.

Household use = general supply + controlled load (off-peak water heaters). Solar generation
columns are not used. The data dictionary does not say whether READING_DATETIME is the start
or the end of the half hour; the times are used as written.
"""
import subprocess
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["home", "time", "general_kwh", "controlled_kwh"]
RAW_COLUMN_POSITIONS = [0, 1, 4, 5]   # the raw header has stray spaces, so columns are taken by position
HALF_HOUR = np.timedelta64(30, "m")


@contextmanager
def open_raw(source: Path):
    """Open the raw readings as a text stream: a plain .csv file, or a .7z file read through `7zz`."""
    if source.suffix == ".7z":
        process = subprocess.Popen(["7zz", "x", "-so", str(source)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            yield process.stdout
        finally:
            process.stdout.close()
            process.wait()
    else:
        with source.open("rb") as handle:
            yield handle


def read_chunks(stream, chunk_rows: int = 2_000_000):
    """Yield the raw readings piece by piece with the columns home, time, general_kwh, controlled_kwh."""
    reader = pd.read_csv(
        stream,
        header=0,
        usecols=RAW_COLUMN_POSITIONS,
        names=COLUMNS,
        dtype={"home": "int64", "time": "string", "general_kwh": "float32", "controlled_kwh": "float32"},
        chunksize=chunk_rows,
    )
    for chunk in reader:
        chunk["time"] = pd.to_datetime(chunk["time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
        yield chunk.dropna(subset=["time"])


def monthly_counts(stream, chunk_rows: int = 2_000_000) -> pd.DataFrame:
    """Count the readings of every home in every month: rows are homes, columns are months like 2013-01.

    Use it to choose a period in which many homes have data.
    """
    total = None
    for chunk in read_chunks(stream, chunk_rows):
        counts = chunk.groupby(["home", chunk["time"].dt.strftime("%Y-%m")]).size()
        total = counts if total is None else total.add(counts, fill_value=0)
    if total is None:
        raise ValueError("No readings found")
    return total.unstack(fill_value=0).astype(int).sort_index(axis=1)


def half_hourly_use(stream, start: str, end: str, chunk_rows: int = 2_000_000) -> dict[int, np.ndarray]:
    """Return each home's use in kWh for every half hour of [start, end); NaN where there is no reading.

    Use is general supply plus controlled load. If a home has two readings for the same half
    hour, the later one in the file is kept.
    """
    start_time, end_time = np.datetime64(pd.Timestamp(start)), np.datetime64(pd.Timestamp(end))
    slots = int((end_time - start_time) / HALF_HOUR)
    homes: dict[int, np.ndarray] = {}
    for chunk in read_chunks(stream, chunk_rows):
        times = chunk["time"].to_numpy()
        inside = (times >= start_time) & (times < end_time)
        if not inside.any():
            continue
        chunk = chunk[inside]
        offset = chunk["time"].to_numpy() - start_time
        on_grid = offset % HALF_HOUR == np.timedelta64(0, "m")
        slot = (offset // HALF_HOUR).astype(int)
        use = chunk["general_kwh"].to_numpy() + np.nan_to_num(chunk["controlled_kwh"].to_numpy())
        home_ids = chunk["home"].to_numpy()
        for home in np.unique(home_ids):
            rows = (home_ids == home) & on_grid
            if home not in homes:
                homes[home] = np.full(slots, np.nan, dtype=np.float32)
            homes[home][slot[rows]] = use[rows]
    return homes


def hourly_homes(
    half_hourly: dict[int, np.ndarray],
    start: str,
    max_gap_hours: int = 2,
    max_zero_share: float = 0.5,
) -> tuple[dict[str, pd.Series], dict[str, int]]:
    """Return one complete hourly series (kWh) per home, and how many homes were left out for each reason.

    - An hour is the sum of its two half hours. If either is missing, the hour is missing.
    - Gaps of up to `max_gap_hours` hours are filled by straight-line interpolation.
    - A home that still has a missing hour is left out, so every home has the same hours.
    - A home where more than `max_zero_share` of the hours are zero is left out (empty or
      disconnected home), as is a home with any negative reading.
    """
    homes, reasons = {}, {"hours still missing": 0, "mostly zero": 0, "negative readings": 0}
    for home in sorted(half_hourly):
        values = half_hourly[home]
        hours = pd.date_range(pd.Timestamp(start), periods=len(values) // 2, freq="h")
        hourly = pd.Series(values[: len(hours) * 2].reshape(-1, 2).sum(axis=1).astype(float), index=hours)
        if max_gap_hours > 0:
            hourly = hourly.interpolate(limit=max_gap_hours, limit_area="inside")
        if hourly.isna().any():
            reasons["hours still missing"] += 1
        elif (hourly < 0).any():
            reasons["negative readings"] += 1
        elif (hourly == 0).mean() > max_zero_share:
            reasons["mostly zero"] += 1
        else:
            homes[str(home)] = hourly
    return homes, reasons

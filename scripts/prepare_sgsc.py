"""Turn the Smart-Grid Smart-City readings into one hourly CSV file per household.

Usage:
    # 1. See which months have data for how many homes (reads the whole file once, about 15 minutes):
    python scripts/prepare_sgsc.py --input data/raw/sgsc/cd_interval_reading.csv.7z --coverage
    # 2. Write the client files for a period:
    python scripts/prepare_sgsc.py --input data/raw/sgsc/cd_interval_reading.csv.7z --homes 1000

Get the raw data first (see data/README.md) and keep it in data/raw/sgsc/, which Git ignores.
Reading a .7z file needs the `7zz` command (macOS: `brew install sevenzip`).
The data is open (Creative Commons Attribution 3.0 Australia).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.lcl import choose_homes, write_client_files  # noqa: E402
from src.data.sgsc import half_hourly_use, hourly_homes, monthly_counts, open_raw  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Smart-Grid Smart-City data for federated runs.")
    parser.add_argument("--input", required=True, type=Path, help="The raw readings: the .7z file or the unpacked .csv")
    parser.add_argument("--coverage", action="store_true", help="Only count readings per home and month, then stop")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/sgsc", help="Folder for the client files")
    parser.add_argument("--start", default="2013-09-01", help="First day (included)")
    parser.add_argument("--end", default="2014-03-01", help="Last day (not included)")
    parser.add_argument("--homes", type=int, default=1000, help="Number of households to keep (0 = all complete ones)")
    parser.add_argument("--max-gap-hours", type=int, default=2, help="Longest gap that is filled by interpolation")
    parser.add_argument("--max-zero-share", type=float, default=0.5, help="Leave out homes with more zero hours than this")
    parser.add_argument("--seed", type=int, default=42, help="Seed for choosing the households")
    parser.add_argument("--prefix", default="D004_sgsc", help="File name prefix (Dataset ID from the Dataset Register)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.coverage:
        with open_raw(args.input) as stream:
            counts = monthly_counts(stream)
        path = args.out / f"{args.prefix}_readings_per_home_and_month.csv"
        counts.to_csv(path)
        print(f"{len(counts)} homes. Saved the counts to {path}.")
        print("Homes with at least 90% of a month's half hours:")
        days = {month: (pd_month_days(month)) for month in counts.columns}
        for month in counts.columns:
            print(f"  {month}: {int((counts[month] >= 0.9 * 48 * days[month]).sum())}")
        return

    with open_raw(args.input) as stream:
        half_hourly = half_hourly_use(stream, args.start, args.end)
    homes, left_out = hourly_homes(half_hourly, args.start, args.max_gap_hours, args.max_zero_share)
    if not homes:
        raise SystemExit(f"No complete homes for {args.start} to {args.end}. Left out: {left_out}")
    names = choose_homes(homes, args.homes, args.seed) if args.homes > 0 else sorted(homes, key=int)
    paths = write_client_files(homes, names, args.out, args.prefix)

    summary = {
        "source": str(args.input),
        "start": args.start,
        "end": args.end,
        "max_gap_hours": args.max_gap_hours,
        "max_zero_share": args.max_zero_share,
        "seed": args.seed,
        "homes_with_readings_in_period": len(half_hourly),
        "complete_homes": len(homes),
        "homes_left_out": left_out,
        "homes_written": len(paths),
        "hours_per_home": int(len(homes[names[0]])),
        "mean_kwh_per_hour": round(float(sum(homes[name].mean() for name in names) / len(names)), 4),
        "homes": names,
    }
    (args.out / f"{args.prefix}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Wrote {len(paths)} homes with {summary['hours_per_home']} hours each to {args.out} "
        f"({len(homes)} complete homes were available; left out: {left_out})."
    )


def pd_month_days(month: str) -> int:
    """Number of days in a month written like 2013-02."""
    import pandas as pd

    return pd.Period(month).days_in_month


if __name__ == "__main__":
    main()

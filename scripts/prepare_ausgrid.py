"""Turn the raw Ausgrid solar home files into one hourly CSV file per household.

Usage:
    python scripts/prepare_ausgrid.py --input data/raw/ausgrid

Get the raw data first (see data/README.md) and unpack it into data/raw/ausgrid/, which
Git ignores. The data is open (Creative Commons Attribution 3.0 Australia): it may be
shared with the team as long as Ausgrid is named as the source.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.ausgrid import hourly_homes, read_raw  # noqa: E402
from src.data.lcl import choose_homes, write_client_files  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Ausgrid solar home data for federated runs.")
    parser.add_argument("--input", required=True, type=Path, help="Folder with the yearly CSV files, or one of them")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/ausgrid", help="Folder for the client files")
    parser.add_argument("--start", default="2010-09-01", help="First day (included)")
    parser.add_argument("--end", default="2011-03-01", help="Last day (not included)")
    parser.add_argument("--homes", type=int, default=100, help="Number of households to keep (0 = all complete ones)")
    parser.add_argument("--max-gap-hours", type=int, default=2, help="Longest gap that is filled by interpolation")
    parser.add_argument("--seed", type=int, default=42, help="Seed for choosing the households")
    parser.add_argument("--prefix", default="D003_ausgrid", help="File name prefix (Dataset ID from the Dataset Register)")
    args = parser.parse_args()

    frame = read_raw(args.input, args.start, args.end)
    homes, dropped = hourly_homes(frame, args.start, args.end, args.max_gap_hours)
    if not homes:
        raise SystemExit(f"No complete homes for {args.start} to {args.end}. Left out: {dropped}")
    names = choose_homes(homes, args.homes, args.seed) if args.homes > 0 else sorted(homes, key=int)
    paths = write_client_files(homes, names, args.out, args.prefix)

    with_controlled_load = set(frame.loc[frame["category"] == "CL", "home"])
    summary = {
        "source": str(args.input),
        "start": args.start,
        "end": args.end,
        "max_gap_hours": args.max_gap_hours,
        "seed": args.seed,
        "homes_in_period": int(frame["home"].nunique()),
        "complete_homes": len(homes),
        "homes_written": len(paths),
        "homes_written_with_controlled_load": len(with_controlled_load & set(names)),
        "hours_per_home": int(len(homes[names[0]])),
        "mean_kwh_per_hour": round(float(sum(homes[name].mean() for name in names) / len(names)), 4),
        "homes": names,
        "homes_left_out": dropped,
    }
    (args.out / f"{args.prefix}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"Wrote {len(paths)} homes with {summary['hours_per_home']} hours each to {args.out} "
        f"({len(homes)} complete homes were available)."
    )
    for home, reason in dropped.items():
        print(f"Left out home {home}: {reason}")


if __name__ == "__main__":
    main()

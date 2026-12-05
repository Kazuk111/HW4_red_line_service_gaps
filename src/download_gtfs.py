"""Download the LAMP GTFS schedule archive (published schedules, one Parquet per GTFS table per year).

Source: https://performancedata.mbta.com/lamp/gtfs_archive/YYYY/<table>.parquet
Each row carries gtfs_active_date / gtfs_end_date (int YYYYMMDD) telling which service dates it applies to.

Usage:
    python -m src.download_gtfs --years 2024 2025 2026
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.download_lamp import DownloadError, fetch

BASE_URL = "https://performancedata.mbta.com/lamp/gtfs_archive"
TABLES = ["feed_info", "calendar", "calendar_dates", "trips", "stops", "stop_times"]
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "gtfs"


def download_year(year: int, out_dir: Path, overwrite: bool = False) -> list[Path]:
    """Download every table in TABLES for one archive year.

    Args:
        year: Archive partition year.
        out_dir: Destination root; files go to out_dir/<year>/<table>.parquet.
        overwrite: Re-download files that already exist.

    Returns:
        Paths of the files on disk.
    """
    paths = []
    for t in TABLES:
        dest = out_dir / str(year) / f"{t}.parquet"
        if dest.exists() and not overwrite:
            paths.append(dest)
            continue
        data = fetch(f"{BASE_URL}/{year}/{t}.parquet", timeout=300)
        if not data.startswith(b"PAR1"):
            raise DownloadError(f"{year}/{t}: response is not a Parquet file")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        paths.append(dest)
        print(f"{year}/{t}.parquet ({len(data):,} bytes)")
    return paths


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", nargs="+", type=int, required=True)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    try:
        for y in a.years:
            download_year(y, a.out, a.overwrite)
    except DownloadError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

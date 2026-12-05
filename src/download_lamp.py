"""Download MBTA LAMP subway performance files (one Parquet file per service date).

Source: https://performancedata.mbta.com (MBTA LAMP team, code at github.com/mbta/lamp).
License: MassDOT Developers License Agreement.

Usage:
    python -m src.download_lamp --dates 2026-11-18 2026-11-22
    python -m src.download_lamp --start 2024-01-01 --end 2024-01-31
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import requests

BASE_URL = "https://performancedata.mbta.com/lamp/subway-on-time-performance-v1"
INDEX_URL = f"{BASE_URL}/index.csv"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "lamp"
USER_AGENT = "hw4-mbta-delay-study/0.1 (academic project)"


class DownloadError(RuntimeError):
    """Raised when a file cannot be downloaded after all retries."""


def fetch(url: str, retries: int = 4, backoff: float = 2.0, timeout: int = 60) -> bytes:
    """Fetch a URL with exponential-backoff retries.

    Args:
        url: URL to fetch.
        retries: Maximum number of attempts.
        backoff: Base of the exponential wait between attempts, in seconds.
        timeout: Per-request timeout in seconds.

    Returns:
        The response body as bytes.
    """
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
            if r.status_code == 404:
                raise DownloadError(f"404 Not Found: {url} (no file published for this date?)")
            r.raise_for_status()
            return r.content
        except DownloadError:
            raise
        except requests.RequestException as e:
            last_err = e
            wait = backoff**attempt
            print(f"  attempt {attempt}/{retries} failed ({e}); retrying in {wait:.0f}s", file=sys.stderr)
            time.sleep(wait)
    raise DownloadError(f"Giving up on {url} after {retries} attempts: {last_err}")


def load_index(out_dir: Path, refresh: bool = False) -> dict[str, dict]:
    """Load (and cache) LAMP's index.csv, keyed by service_date string.

    Args:
        out_dir: Directory where index.csv is cached.
        refresh: If True, re-download the index even if a cached copy exists.

    Returns:
        Mapping from 'YYYY-MM-DD' to the index row (size_bytes, last_modified, file_url).
    """
    path = out_dir / "index.csv"
    if refresh or not path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(INDEX_URL))
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    expected = {"size_bytes", "last_modified", "service_date", "file_url"}
    if not rows or not expected.issubset(rows[0].keys()):
        raise ValueError(f"index.csv schema changed; expected columns {sorted(expected)}, got {list(rows[0].keys()) if rows else 'no rows'}")
    return {r["service_date"]: r for r in rows}


def download_date(d: str, index: dict[str, dict], out_dir: Path, overwrite: bool = False) -> Path:
    """Download one service date's Parquet file, verifying its size against the index.

    Args:
        d: Service date as 'YYYY-MM-DD'.
        index: Parsed index from load_index().
        out_dir: Destination directory.
        overwrite: Re-download even if a file of the expected size already exists.

    Returns:
        Path to the downloaded Parquet file.
    """
    if d not in index:
        raise DownloadError(f"{d} is not listed in LAMP index.csv (range {min(index)} .. {max(index)})")
    row = index[d]
    dest = out_dir / Path(row["file_url"]).name
    expected_size = int(row["size_bytes"])
    if dest.exists() and dest.stat().st_size == expected_size and not overwrite:
        return dest
    data = fetch(row["file_url"])
    if len(data) != expected_size:
        print(f"  warning: {d} size {len(data)} != index size {expected_size} (file may have been republished)", file=sys.stderr)
    if not data.startswith(b"PAR1"):
        raise DownloadError(f"{d}: response is not a Parquet file (missing PAR1 magic bytes)")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def date_range(start: str, end: str) -> list[str]:
    """Return every date from start to end inclusive as 'YYYY-MM-DD' strings."""
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    if e < s:
        raise ValueError(f"--end {end} is before --start {start}")
    return [(s + timedelta(days=i)).isoformat() for i in range((e - s).days + 1)]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dates", nargs="*", default=[], help="Explicit service dates (YYYY-MM-DD)")
    p.add_argument("--start", help="Range start (YYYY-MM-DD)")
    p.add_argument("--end", help="Range end, inclusive (YYYY-MM-DD)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--refresh-index", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)

    dates = list(a.dates)
    if a.start or a.end:
        if not (a.start and a.end):
            p.error("--start and --end must be given together")
        dates += date_range(a.start, a.end)
    if not dates:
        p.error("give --dates or --start/--end")

    index = load_index(a.out, refresh=a.refresh_index)
    failed = []
    for d in dates:
        try:
            path = download_date(d, index, a.out, overwrite=a.overwrite)
            print(f"{d}: {path.name} ({path.stat().st_size:,} bytes)")
        except (DownloadError, ValueError) as e:
            print(f"{d}: FAILED - {e}", file=sys.stderr)
            failed.append(d)
    if failed:
        print(f"{len(failed)} of {len(dates)} dates failed: {failed}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

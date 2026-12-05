"""Download hourly historical weather for Boston from the Open-Meteo archive API (no API key).

Source: https://open-meteo.com/en/docs/historical-weather-api (data: reanalysis, CC BY 4.0).
Point: Park Street station (42.356, -71.062); Open-Meteo snaps this to its nearest grid cell,
whose coordinates are saved next to the CSV.

Usage:
    python -m src.download_weather --start 2024-01-01 --end 2026-11-30
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.download_lamp import DownloadError, fetch

API = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON = 42.356, -71.062
VARS = ["temperature_2m", "precipitation", "rain", "snowfall", "snow_depth", "wind_speed_10m"]
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "weather"


def download(start: str, end: str, out_dir: Path) -> Path:
    """Fetch hourly weather for [start, end] and write a CSV plus a metadata JSON.

    Args:
        start: First date, 'YYYY-MM-DD'.
        end: Last date (inclusive), 'YYYY-MM-DD'.
        out_dir: Destination directory.

    Returns:
        Path of the written CSV.
    """
    url = (f"{API}?latitude={LAT}&longitude={LON}&start_date={start}&end_date={end}"
           f"&hourly={','.join(VARS)}&timezone=America%2FNew_York")
    payload = json.loads(fetch(url, timeout=120))
    if "hourly" not in payload:
        raise DownloadError(f"Open-Meteo returned no hourly data: {payload.get('reason', payload)}")
    hourly = payload["hourly"]
    missing = [v for v in VARS + ["time"] if v not in hourly]
    if missing:
        raise DownloadError(f"Open-Meteo response is missing variables {missing}")
    df = pd.DataFrame(hourly).rename(columns={"time": "local_time"})
    out_dir.mkdir(parents=True, exist_ok=True)
    csv = out_dir / "open_meteo_boston_hourly.csv"
    df.to_csv(csv, index=False)
    meta = {k: v for k, v in payload.items() if k != "hourly"}
    meta |= {"request_url": url, "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "rows": len(df), "null_counts": df.isna().sum().to_dict()}
    (out_dir / "open_meteo_boston_hourly.meta.json").write_text(json.dumps(meta, indent=2))
    return csv


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args(argv)
    try:
        path = download(a.start, a.end, a.out)
    except DownloadError as e:
        print(f"FAILED: {e}", file=sys.stderr)
        return 1
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

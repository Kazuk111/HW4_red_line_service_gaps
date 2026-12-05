"""Actual Red Line departures (one row per train leaving a station) from LAMP daily files.

Departure time = the next stop's move_timestamp on the same trip (first moment the train is reported in transit
to the next stop). Fallbacks: stop_timestamp + dwell_time_seconds, then stop_timestamp.
A trip's final row is an arrival, not a departure, unless LAMP still reports a headway for it.

Usage:
    python -m src.departures --start 2024-01-01 --end 2026-11-30
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.lamp_io import RAW_DIR, RED_STATIONS, TZ, check_schema

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "processed"
COLS = ["service_date", "trunk_route_id", "trip_id", "direction_id", "stop_sequence", "parent_station",
        "move_timestamp", "stop_timestamp", "dwell_time_seconds", "headway_trunk_seconds"]


def departures_from_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw LAMP rows (any routes) into Red Line departure events.

    Args:
        raw: Rows of one or more LAMP daily files.

    Returns:
        Frame with service_date, parent_station, direction_id, dep_sec, headway_s, trip_id, is_added_trip.
    """
    df = raw[raw.trunk_route_id == "Red"].copy()
    if df.empty:
        return pd.DataFrame(columns=["service_date", "parent_station", "direction_id", "dep_sec", "headway_s",
                                     "trip_id", "is_added_trip"])
    unknown = set(df.parent_station.dropna()) - set(RED_STATIONS)
    if unknown:
        raise ValueError(f"Unknown Red Line parent_station values {sorted(unknown)}; station list needs updating")
    df = df.dropna(subset=["parent_station"]).sort_values(["service_date", "trip_id", "stop_sequence"])
    g = df.groupby(["service_date", "trip_id"])
    next_move = g.move_timestamp.shift(-1)
    is_last = g.stop_sequence.transform("max") == df.stop_sequence
    dep_ts = next_move.fillna(df.stop_timestamp + df.dwell_time_seconds).fillna(df.stop_timestamp)
    keep = (~is_last | df.headway_trunk_seconds.notna()) & dep_ts.notna()
    df, dep_ts = df[keep], dep_ts[keep]
    midnight = pd.to_datetime(df.service_date.astype(str), format="%Y%m%d").dt.tz_localize(TZ)
    local = pd.to_datetime(dep_ts.astype("int64"), unit="s", utc=True).dt.tz_convert(TZ)
    out = pd.DataFrame({
        "service_date": df.service_date.astype("int64"),
        "parent_station": df.parent_station,
        "direction_id": df.direction_id.astype(bool),
        "dep_sec": (local - midnight).dt.total_seconds(),
        "headway_s": df.headway_trunk_seconds.astype("float64"),
        "trip_id": df.trip_id,
        "is_added_trip": df.trip_id.str.startswith("ADDED"),
    })
    # Sanity: a departure must happen on its service day (allow up to 4:00 am next day).
    bad = (out.dep_sec < 3 * 3600) | (out.dep_sec > 28 * 3600)
    return out[~bad].reset_index(drop=True)


def build(start: str, end: str, raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build departures for all dates in [start, end].

    Returns:
        (departures, empty_dates, missing_dates). Empty files are LAMP outages and are reported, not filled.
    """
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    index_path = raw_dir / "index.csv"
    if not index_path.exists():
        raise FileNotFoundError(f"{index_path} missing; run `python -m src.download_lamp --refresh-index ...`")
    published = set(pd.read_csv(index_path).service_date.astype(str))
    frames, empty, missing = [], [], []
    for i in range((e - s).days + 1):
        d = (s + timedelta(days=i)).isoformat()
        path = raw_dir / f"{d}-subway-on-time-performance-v1.parquet"
        if d not in published:  # LAMP never published this day: an outage, like an empty file
            empty.append(d)
            continue
        if not path.exists():
            missing.append(d)
            continue
        raw = pd.read_parquet(path, columns=None)
        check_schema(raw, path.name)
        raw = raw[COLS]
        if raw.empty:
            empty.append(d)
            continue
        frames.append(departures_from_frame(raw))
    if missing:
        raise FileNotFoundError(f"{len(missing)} LAMP files missing (first: {missing[:5]}); "
                                f"run `python -m src.download_lamp --start {start} --end {end}`")
    return pd.concat(frames, ignore_index=True), empty, missing


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    a = ap.parse_args()
    dep, empty, _ = build(a.start, a.end)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dep.to_parquet(OUT_DIR / "red_departures.parquet", index=False)
    (OUT_DIR / "lamp_empty_dates.txt").write_text("\n".join(empty) + "\n")
    print(f"departures: {len(dep):,}; service dates: {dep.service_date.nunique()}; empty LAMP dates: {len(empty)}")
    # Consistency check: LAMP headway vs. our own departure-time differences.
    d = dep.sort_values(["service_date", "parent_station", "direction_id", "dep_sec"])
    own = d.groupby(["service_date", "parent_station", "direction_id"]).dep_sec.diff()
    both = pd.DataFrame({"lamp": d.headway_s, "own": own}).dropna()
    diff = (both.lamp - both.own).abs()
    print(f"|LAMP headway - own diff| (s): median {diff.median():.0f}, p90 {diff.quantile(.9):.0f}, "
          f"share within 30 s {np.mean(diff <= 30):.3f} (n={len(both):,})")


if __name__ == "__main__":
    main()

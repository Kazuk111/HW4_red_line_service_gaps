"""Load MBTA LAMP subway Parquet files and add derived time/segment columns.

All derived columns here use only fields that describe the event itself; no
cross-row aggregation that could leak future information is done in this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "lamp"
TZ = "America/New_York"

# Columns we rely on. If LAMP changes its schema, fail loudly instead of silently
# producing NaN labels.
REQUIRED_COLUMNS = {
    "service_date": "int64",
    "trunk_route_id": "string",
    "branch_route_id": "string",
    "trip_id": "string",
    "direction_id": "bool",
    "stop_sequence": "int16",
    "parent_station": "string",
    "move_timestamp": "int64",
    "stop_timestamp": "int64",
    "travel_time_seconds": "int64",
    "headway_trunk_seconds": "int64",
    "scheduled_travel_time": "int64",
    "scheduled_headway_trunk": "int64",
    "scheduled_departure_time": "int64",
    "start_time": "int64",
}

# Red Line parent stations in north-to-south trunk order, then the two branches.
RED_STATIONS = {
    "place-alfcl": "Alewife", "place-davis": "Davis", "place-portr": "Porter",
    "place-harsq": "Harvard", "place-cntsq": "Central", "place-knncl": "Kendall/MIT",
    "place-chmnl": "Charles/MGH", "place-pktrm": "Park Street", "place-dwnxg": "Downtown Crossing",
    "place-sstat": "South Station", "place-brdwy": "Broadway", "place-andrw": "Andrew",
    "place-jfk": "JFK/UMass",
    "place-shmnl": "Savin Hill", "place-fldcr": "Fields Corner", "place-smmnl": "Shawmut",
    "place-asmnl": "Ashmont",
    "place-nqncy": "North Quincy", "place-wlsta": "Wollaston", "place-qnctr": "Quincy Center",
    "place-qamnl": "Quincy Adams", "place-brntn": "Braintree",
}


class SchemaError(ValueError):
    """Raised when a LAMP file is missing columns this project depends on."""


def check_schema(df: pd.DataFrame, source: str) -> None:
    """Raise SchemaError if any required column is missing from df.

    Args:
        df: Raw LAMP frame.
        source: File name, used in the error message.
    """
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise SchemaError(f"{source}: missing columns {missing}; LAMP schema may have changed")


def service_dates_on_disk(raw_dir: Path = RAW_DIR) -> list[str]:
    """Return the sorted service dates ('YYYY-MM-DD') that have a Parquet file in raw_dir."""
    return sorted(p.name[:10] for p in raw_dir.glob("*-subway-on-time-performance-v1.parquet"))


def load_days(dates: list[str], route: str = "Red", raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load one trunk route for the given service dates, skipping empty files.

    Args:
        dates: Service dates as 'YYYY-MM-DD'.
        route: trunk_route_id to keep (e.g. 'Red').
        raw_dir: Directory containing the downloaded Parquet files.

    Returns:
        Concatenated frame with derived columns (see add_derived_columns).
    """
    frames, empty, missing = [], [], []
    for d in dates:
        path = raw_dir / f"{d}-subway-on-time-performance-v1.parquet"
        if not path.exists():
            missing.append(d)
            continue
        df = pd.read_parquet(path)
        check_schema(df, path.name)
        if df.empty:
            empty.append(d)
            continue
        frames.append(df[df["trunk_route_id"] == route])
    if missing:
        raise FileNotFoundError(f"No LAMP file on disk for {missing}; run `python -m src.download_lamp --dates ...` first")
    if empty:
        print(f"note: skipped {len(empty)} empty LAMP file(s) (data outage, not 'no delay'): {empty}")
    if not frames:
        raise ValueError("No non-empty LAMP files for the requested dates")
    return add_derived_columns(pd.concat(frames, ignore_index=True))


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add local times, service-day seconds, and previous-station segment keys.

    Args:
        df: Raw LAMP rows for one route.

    Returns:
        Copy of df with: service_day (Timestamp), stop_local (tz-aware), stop_sec
        (seconds after service-day midnight, can exceed 86400), is_added_trip,
        prev_station, segment.
    """
    out = df.copy()
    out["service_day"] = pd.to_datetime(out["service_date"].astype(str), format="%Y%m%d")
    midnight = out["service_day"].dt.tz_localize(TZ)
    out["stop_local"] = pd.to_datetime(out["stop_timestamp"], unit="s", utc=True).dt.tz_convert(TZ)
    out["stop_sec"] = (out["stop_local"] - midnight).dt.total_seconds()
    out["is_added_trip"] = out["trip_id"].str.startswith("ADDED")
    out = out.sort_values(["service_date", "trip_id", "stop_sequence"]).reset_index(drop=True)
    out["prev_station"] = out.groupby(["service_date", "trip_id"])["parent_station"].shift(1)
    out["segment"] = np.where(out["prev_station"].notna(), out["prev_station"] + ">" + out["parent_station"], None)
    return out

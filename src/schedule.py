"""Planned Red Line departures and planned headways from the LAMP GTFS archive.

For each service date we pick the GTFS records whose [gtfs_active_date, gtfs_end_date] range contains that date,
resolve the active service_ids (calendar + calendar_dates), and list every planned departure of a Red Line trip from
each parent station (the trip's final stop is an arrival, not a departure, and is dropped).

The schedule is published before the service day, so everything derived here is legitimately known at prediction time.

Usage:
    python -m src.schedule --start 2024-01-01 --end 2026-11-30
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
GTFS_DIR = ROOT / "data" / "raw" / "gtfs"
OUT_DIR = ROOT / "data" / "processed"
BIN_SEC = 30 * 60
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def _read(year: int, table: str, columns: list[str], filt=None) -> pd.DataFrame:
    path = GTFS_DIR / str(year) / f"{table}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m src.download_gtfs --years {year}`")
    t = ds.dataset(path).to_table(columns=columns, filter=filt)
    return t.to_pandas()


def gtfs_time_to_sec(s: pd.Series) -> pd.Series:
    """Convert GTFS 'HH:MM:SS' strings (hours may exceed 23) to seconds after service-day midnight."""
    parts = s.str.split(":", expand=True)
    if parts.shape[1] != 3:
        raise ValueError("GTFS time strings must look like HH:MM:SS")
    return parts[0].astype(int) * 3600 + parts[1].astype(int) * 60 + parts[2].astype(int)


def load_year(year: int) -> dict[str, pd.DataFrame]:
    """Load the Red Line slice of one archive year."""
    rng = ["gtfs_active_date", "gtfs_end_date"]
    trips = _read(year, "trips", ["route_id", "service_id", "trip_id", "direction_id", *rng],
                  ds.field("route_id") == "Red")
    if trips.empty:
        raise ValueError(f"GTFS {year}: no trips with route_id == 'Red' (schema or naming change?)")
    st = _read(year, "stop_times", ["trip_id", "departure_time", "stop_id", "stop_sequence", *rng],
               ds.field("trip_id").isin(trips.trip_id.unique().tolist()))
    stops = _read(year, "stops", ["stop_id", "parent_station"])
    cal = _read(year, "calendar", ["service_id", *WEEKDAYS, "start_date", "end_date", *rng])
    cd = _read(year, "calendar_dates", ["service_id", "date", "exception_type", *rng])
    st["dep_sec"] = gtfs_time_to_sec(st.departure_time)
    return {"trips": trips, "stop_times": st, "stops": stops, "calendar": cal, "calendar_dates": cd}


def _valid(df: pd.DataFrame, d: int) -> pd.DataFrame:
    return df[(df.gtfs_active_date <= d) & (df.gtfs_end_date >= d)]


def planned_departures_for_date(day: date, g: dict[str, pd.DataFrame], parent: pd.Series) -> pd.DataFrame:
    """Planned departures (station, direction, dep_sec) for one service date.

    Args:
        day: Service date.
        g: Tables from load_year for day's year.
        parent: Mapping stop_id -> parent_station.

    Returns:
        Frame with service_date (int), parent_station, direction_id (bool), dep_sec.
    """
    d = int(day.strftime("%Y%m%d"))
    cal = _valid(g["calendar"], d)
    cal = cal[(cal.start_date <= d) & (cal.end_date >= d) & (cal[WEEKDAYS[day.weekday()]] == 1)]
    cd = _valid(g["calendar_dates"], d)
    cd = cd[cd.date == d]
    services = (set(cal.service_id) | set(cd.service_id[cd.exception_type == 1])) - set(cd.service_id[cd.exception_type == 2])
    trips = _valid(g["trips"], d)
    trips = trips[trips.service_id.isin(services)].drop_duplicates("trip_id")
    st = _valid(g["stop_times"], d)
    st = st[st.trip_id.isin(trips.trip_id)].drop_duplicates(["trip_id", "stop_sequence"])
    if st.empty:
        return pd.DataFrame(columns=["service_date", "parent_station", "direction_id", "dep_sec"])
    last = st.groupby("trip_id").stop_sequence.transform("max")
    st = st[st.stop_sequence < last]  # final stop is an arrival only
    out = st.merge(trips[["trip_id", "direction_id"]], on="trip_id")
    out["parent_station"] = out.stop_id.map(parent)
    if out.parent_station.isna().any():
        bad = sorted(out.stop_id[out.parent_station.isna()].unique())[:5]
        raise ValueError(f"{day}: stop_ids without parent_station in GTFS stops: {bad}")
    out["service_date"] = d
    out["direction_id"] = out.direction_id.astype(bool)
    return out[["service_date", "parent_station", "direction_id", "dep_sec"]]


def planned_bins(dep: pd.DataFrame) -> pd.DataFrame:
    """Aggregate planned departures into 30-min bins with the planned (trunk) headway.

    The planned headway of a departure is the gap to the previous planned departure from the same station in the
    same direction (any branch). The first departure of the day takes the next departure's gap.
    A bin's planned headway is the median over its planned departures.
    """
    dep = dep.sort_values(["service_date", "parent_station", "direction_id", "dep_sec"]).copy()
    key = ["service_date", "parent_station", "direction_id"]
    dep["hw"] = dep.groupby(key).dep_sec.diff()
    dep["hw"] = dep["hw"].fillna(dep.groupby(key).hw.shift(-1))
    dep["bin"] = (dep.dep_sec // BIN_SEC).astype(int)
    out = dep.groupby(key + ["bin"]).agg(planned_n=("dep_sec", "size"), planned_hw_s=("hw", "median")).reset_index()
    return out


def build(start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    days = [s + timedelta(days=i) for i in range((e - s).days + 1)]
    deps, cache = [], {}
    for day in days:
        if day.year not in cache:
            cache[day.year] = load_year(day.year)
            g = cache[day.year]
            cache[day.year]["parent"] = g["stops"].dropna().drop_duplicates("stop_id").set_index("stop_id").parent_station
        g = cache[day.year]
        deps.append(planned_departures_for_date(day, g, g["parent"]))
    dep = pd.concat(deps, ignore_index=True)
    return dep, planned_bins(dep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    a = ap.parse_args()
    dep, bins = build(a.start, a.end)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dep.to_parquet(OUT_DIR / "planned_departures.parquet", index=False)
    bins.to_parquet(OUT_DIR / "planned_bins.parquet", index=False)
    per_day = dep.groupby("service_date").size()
    print(f"planned departures: {len(dep):,} over {per_day.size} dates; per-day min/median/max "
          f"{per_day.min()}/{int(per_day.median())}/{per_day.max()}")
    missing = sorted(set(int(d.strftime('%Y%m%d')) for d in pd.date_range(a.start, a.end)) - set(per_day.index))
    print(f"dates with no planned Red Line departures: {len(missing)} {missing[:10]}")
    print(f"planned bins: {len(bins):,}; station-directions: {bins.groupby(['parent_station', 'direction_id']).ngroups}")
    print("planned headway (min) quantiles:", (bins.planned_hw_s / 60).quantile([0.01, 0.1, 0.5, 0.9, 0.99]).round(2).tolist())


if __name__ == "__main__":
    main()

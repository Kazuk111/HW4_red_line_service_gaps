"""Build the modelling table: one row per (service date, station, direction, 30-min bin) with label and features.

Label (DECISIONS.md D4): 1 if a train departing in the bin ends a gap >= 2 x planned headway AND >= planned + 5 min.
A bin with planned service but no departure, lying inside such a gap, is also 1 (see D11).

Features (D10) are computed from information available at the bin start t:
  * calendar + published schedule (known in advance),
  * weather at the hour stamp <= t,
  * lags built ONLY from departures with dep_sec < t (never from labels, which can depend on departures after t).

Usage:
    python -m src.dataset
"""

from __future__ import annotations

import json
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
WEATHER_CSV = ROOT / "data" / "raw" / "weather" / "open_meteo_boston_hourly.csv"
BIN_SEC = 1800
RATIO_K, EXCESS_S = 2.0, 300  # label thresholds (D4)
SD = ["service_date", "parent_station", "direction_id"]

SPLITS = {  # D9 (inclusive service_date ranges)
    "train": (20240101, 20250531),
    "val": (20250601, 20251130),
    "test": (20251201, 20261130),
}

LAG_FEATURES = ["since_last_dep_min", "since_last_ratio", "n_dep_prev30", "dep_ratio_prev30", "gap_prev30",
                "gap_prev60", "maxratio_prev30", "line_gap_share_prev30", "line_dep_ratio_prev30"]
WEATHER_FEATURES = ["temperature_2m", "precipitation", "rain", "snowfall", "snow_depth", "wind_speed_10m",
                    "precip_3h", "snowfall_24h"]
CALENDAR_FEATURES = ["station_dir", "bin", "dow", "month", "is_weekend", "is_holiday"]
SCHEDULE_FEATURES = ["planned_n", "planned_hw_min"]


def assign_split(service_date: pd.Series) -> pd.Series:
    """Map int YYYYMMDD service dates to 'train' / 'val' / 'test' (or NaN if outside all ranges)."""
    out = pd.Series(np.nan, index=service_date.index, dtype=object)
    for name, (lo, hi) in SPLITS.items():
        out[(service_date >= lo) & (service_date <= hi)] = name
    return out


def flag_departures(dep: pd.DataFrame, pbins: pd.DataFrame) -> pd.DataFrame:
    """Attach the planned headway of each departure's bin and flag gap-ending departures.

    Departures in bins without planned service take the nearest planned bin of that station-direction-day.
    """
    dep = dep.copy()
    dep["bin"] = (dep.dep_sec // BIN_SEC).astype(int)
    p = pbins[SD + ["bin", "planned_hw_s"]].sort_values("bin")
    dep = pd.merge_asof(dep.sort_values("bin"), p, on="bin", by=SD, direction="nearest")
    dep["ratio"] = dep.headway_s / dep.planned_hw_s
    dep["flag"] = (dep.headway_s >= RATIO_K * dep.planned_hw_s) & (dep.headway_s - dep.planned_hw_s >= EXCESS_S)
    return dep.sort_values(SD + ["dep_sec"]).reset_index(drop=True)


def bin_aggregates(dep: pd.DataFrame) -> pd.DataFrame:
    """Per (station-direction-day, bin): departures, any gap-ending departure, max headway ratio."""
    return dep.groupby(SD + ["bin"]).agg(n_dep=("dep_sec", "size"), any_flag=("flag", "max"),
                                         max_ratio=("ratio", "max")).reset_index()


def label_bins(grid: pd.DataFrame, dep: pd.DataFrame, agg: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Attach labels to the planned grid and drop bins whose outcome is not observable.

    Exclusions: station-direction-days with no observed departure (closure or data gap); bins entirely before the
    first or after the last observed departure of that station-direction-day; bins in which the whole line shows no
    departure (feed outage).
    """
    stats = {"grid_bins": int(len(grid))}
    g = grid.merge(agg, on=SD + ["bin"], how="left")
    g["n_dep"] = g.n_dep.fillna(0).astype(int)
    g["any_flag"] = g.any_flag.astype("boolean").fillna(False).astype(bool)

    span = dep.groupby(SD).dep_sec.agg(first_dep="min", last_dep="max").reset_index()
    g = g.merge(span, on=SD, how="left")
    no_service = g.first_dep.isna()
    t0, t1 = g.bin * BIN_SEC, (g.bin + 1) * BIN_SEC
    outside = ~no_service & ((t1 <= g.first_dep) | (t0 > g.last_dep))
    line_n = agg.groupby(["service_date", "bin"]).n_dep.sum().rename("line_n_dep").reset_index()
    g = g.merge(line_n, on=["service_date", "bin"], how="left")
    line_outage = g.line_n_dep.fillna(0) == 0
    drop = no_service | outside | line_outage
    stats |= {"excluded_no_departures_that_day": int(no_service.sum()),
              "excluded_before_first_or_after_last_departure": int((outside & ~no_service).sum()),
              "excluded_line_wide_no_departures": int((line_outage & ~no_service & ~outside).sum())}
    g = g[~drop].copy()

    # Bins with planned service but no departure: label from the gap that spans the bin.
    empty = g.n_dep == 0
    e = g.loc[empty, SD + ["bin", "planned_hw_s"]].copy()
    e["t"] = (e.bin * BIN_SEC).astype(float)
    d = dep[SD + ["dep_sec"]].sort_values("dep_sec")
    e = e.sort_values("t")
    prev = pd.merge_asof(e, d.rename(columns={"dep_sec": "prev_dep"}), left_on="t", right_on="prev_dep",
                         by=SD, direction="backward")
    nxt = pd.merge_asof(e, d.rename(columns={"dep_sec": "next_dep"}), left_on="t", right_on="next_dep",
                        by=SD, direction="forward")
    e["gap"] = nxt.next_dep.to_numpy() - prev.prev_dep.to_numpy()
    e["empty_label"] = (e.gap >= RATIO_K * e.planned_hw_s) & (e.gap - e.planned_hw_s >= EXCESS_S)
    g = g.merge(e[SD + ["bin", "empty_label"]], on=SD + ["bin"], how="left")
    g["label"] = np.where(g.n_dep > 0, g.any_flag, g.empty_label.astype("boolean").fillna(False)).astype(int)
    stats |= {"bins_with_no_departure_kept": int(empty.sum()),
              "of_which_labelled_1": int(g.empty_label.astype("boolean").fillna(False).sum()),
              "rows": int(len(g))}
    return g.drop(columns=["empty_label", "first_dep", "last_dep", "line_n_dep", "any_flag", "n_dep", "max_ratio"]), stats


def lag_features(rows: pd.DataFrame, dep: pd.DataFrame, agg: pd.DataFrame, pbins: pd.DataFrame) -> pd.DataFrame:
    """Lag features for each row, using only departures with dep_sec < bin start.

    Args:
        rows: Frame with SD + ['bin', 'planned_hw_s'].
        dep: Flagged departures (flag_departures output).
        agg: bin_aggregates(dep).
        pbins: Planned bins (for planned departures in the previous bin).

    Returns:
        rows with LAG_FEATURES added.
    """
    r = rows.copy()
    r["t"] = (r.bin * BIN_SEC).astype(float)
    # Minutes since the last departure strictly before t.
    d = dep[SD + ["dep_sec"]].sort_values("dep_sec")
    r = r.sort_values("t")
    r = pd.merge_asof(r, d.rename(columns={"dep_sec": "last_dep"}), left_on="t", right_on="last_dep", by=SD,
                      direction="backward", allow_exact_matches=False)
    r["since_last_dep_min"] = (r.t - r.last_dep) / 60
    r["since_last_ratio"] = (r.t - r.last_dep) / r.planned_hw_s
    # Previous bin [t-30min, t) and the one before it: departures there all happened before t.
    a = agg[SD + ["bin", "n_dep", "any_flag", "max_ratio"]]
    p1 = a.assign(bin=a.bin + 1).rename(columns={"n_dep": "n_dep_prev30", "any_flag": "gap_prev30",
                                                 "max_ratio": "maxratio_prev30"})
    p2 = a[SD + ["bin", "any_flag"]].assign(bin=a.bin + 2).rename(columns={"any_flag": "gap_prev30_60"})
    pp = pbins[SD + ["bin", "planned_n"]].assign(bin=pbins.bin + 1).rename(columns={"planned_n": "planned_n_prev30"})
    r = r.merge(p1, on=SD + ["bin"], how="left").merge(p2, on=SD + ["bin"], how="left") \
         .merge(pp, on=SD + ["bin"], how="left")
    r["n_dep_prev30"] = r.n_dep_prev30.fillna(0)
    r["gap_prev30"] = r.gap_prev30.astype("boolean").fillna(False).astype(int)
    r["gap_prev60"] = (r.gap_prev30.astype(bool) | r.gap_prev30_60.astype("boolean").fillna(False).astype(bool)).astype(int)
    r["dep_ratio_prev30"] = r.n_dep_prev30 / r.planned_n_prev30  # NaN if nothing was planned
    # Line-wide state in the previous bin.
    line = a.groupby(["service_date", "bin"]).agg(line_flags=("any_flag", "sum"), line_deps=("n_dep", "sum")).reset_index()
    pl = pbins.groupby(["service_date", "bin"]).agg(line_sd=("planned_n", "size"), line_planned=("planned_n", "sum")).reset_index()
    line = pl.merge(line, on=["service_date", "bin"], how="left").fillna({"line_flags": 0, "line_deps": 0})
    line["line_gap_share_prev30"] = line.line_flags / line.line_sd
    line["line_dep_ratio_prev30"] = line.line_deps / line.line_planned
    line["bin"] = line.bin + 1
    r = r.merge(line[["service_date", "bin", "line_gap_share_prev30", "line_dep_ratio_prev30"]],
                on=["service_date", "bin"], how="left")
    r["line_gap_share_prev30"] = r.line_gap_share_prev30.fillna(0)
    return r.drop(columns=["t", "last_dep", "gap_prev30_60", "planned_n_prev30"])


def add_weather(rows: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Join hourly weather at the latest hour stamp <= bin start (local clock time)."""
    w = weather.copy()
    w["local_time"] = pd.to_datetime(w.local_time)
    missing = [c for c in WEATHER_FEATURES[:6] if c not in w.columns]
    if missing:
        raise ValueError(f"weather file missing columns {missing}")
    w = w.sort_values("local_time")
    w["precip_3h"] = w.precipitation.rolling(3, min_periods=1).sum()   # hours ending at the stamp
    w["snowfall_24h"] = w.snowfall.rolling(24, min_periods=1).sum()
    day = pd.to_datetime(rows.service_date.astype(str), format="%Y%m%d")
    stamp = (day + pd.to_timedelta(rows.bin * BIN_SEC, unit="s")).dt.floor("h")
    out = rows.assign(wx_time=stamp.to_numpy()).merge(w.rename(columns={"local_time": "wx_time"}), on="wx_time", how="left")
    return out


def add_calendar(rows: pd.DataFrame) -> pd.DataFrame:
    day = pd.to_datetime(rows.service_date.astype(str), format="%Y%m%d")
    years = sorted(day.dt.year.unique().tolist())
    hol = holidays.US(subdiv="MA", years=years)
    out = rows.copy()
    out["dow"] = day.dt.dayofweek
    out["month"] = day.dt.month
    out["is_weekend"] = (out.dow >= 5).astype(int)
    out["is_holiday"] = day.dt.date.map(lambda x: x in hol).astype(int)
    out["station_dir"] = out.parent_station + "|" + np.where(out.direction_id, "N", "S")
    out["planned_hw_min"] = out.planned_hw_s / 60
    return out


def build() -> tuple[pd.DataFrame, dict]:
    for f in ["planned_bins.parquet", "red_departures.parquet", "lamp_empty_dates.txt"]:
        if not (PROC / f).exists():
            raise FileNotFoundError(f"{PROC / f} missing; run src.schedule and src.departures first (see README)")
    pbins = pd.read_parquet(PROC / "planned_bins.parquet")
    dep = pd.read_parquet(PROC / "red_departures.parquet")
    empty = {int(x.replace("-", "")) for x in (PROC / "lamp_empty_dates.txt").read_text().split()}
    lo, hi = dep.service_date.min(), dep.service_date.max()
    pbins = pbins[(pbins.service_date >= lo) & (pbins.service_date <= hi) & ~pbins.service_date.isin(empty)]
    dep = flag_departures(dep, pbins)
    agg = bin_aggregates(dep)
    rows, stats = label_bins(pbins, dep, agg)
    rows = lag_features(rows, dep, agg, pbins)
    rows = add_weather(rows, pd.read_csv(WEATHER_CSV))
    rows = add_calendar(rows)
    rows["split"] = assign_split(rows.service_date)
    stats["empty_lamp_dates_excluded"] = len(empty & set(range(lo, hi + 1)))
    stats["weather_missing_rows"] = int(rows.temperature_2m.isna().sum())
    return rows.sort_values(SD + ["bin"]).reset_index(drop=True), stats


def main() -> None:
    rows, stats = build()
    rows.to_parquet(PROC / "dataset.parquet", index=False)
    # Summaries for train/val only: test labels stay unexamined until the final evaluation (D9).
    dev = rows[rows.split.isin(["train", "val"])]
    stats["rows_by_split"] = rows.split.value_counts().to_dict()
    stats["positive_rate_dev"] = dev.groupby("split").label.mean().round(4).to_dict()
    out = ROOT / "results" / "dataset_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

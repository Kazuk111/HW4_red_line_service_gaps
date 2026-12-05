"""EDA: compare two candidate 'delay' labels on Red Line LAMP data.

  (a) headway-based:   actual headway at a station is >= k x the planned headway
  (b) travel-time-based: station-to-station travel time is >= X min longer than usual

Run on a TRAINING-period month only (default Feb 2025) so the label choice does
not peek at the eventual test period. Writes results/eda/label_candidates.json.

Usage:
    python -m scripts.eda_label_candidates --start 2025-02-01 --end 2025-02-28
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.lamp_io import RED_STATIONS, load_days

OUT = Path(__file__).resolve().parents[1] / "results" / "eda"
BIN_MIN = 30  # aggregation bin used to show bin-level prevalence


def dates_between(s: str, e: str) -> list[str]:
    s0, e0 = date.fromisoformat(s), date.fromisoformat(e)
    return [(s0 + timedelta(days=i)).isoformat() for i in range((e0 - s0).days + 1)]


def planned_headway(df: pd.DataFrame) -> pd.Series:
    """Planned headway for every row, taken from the schedule of non-ADDED trips.

    LAMP's scheduled_headway_trunk is unreliable for ADDED trips because they are
    matched to planned trips at a very different time of day. So for each
    (service_date, station, direction, 30-min clock bin) we take the median
    scheduled_headway_trunk of scheduled (non-ADDED) trips, and look that up by the
    row's ACTUAL clock bin. This uses only the published schedule, not outcomes.
    """
    sched = df[~df.is_added_trip & df.scheduled_headway_trunk.notna() & df.scheduled_departure_time.notna()].copy()
    sched["bin"] = (sched.scheduled_departure_time // (BIN_MIN * 60)).astype(int)
    key = ["service_date", "parent_station", "direction_id", "bin"]
    lut = sched.groupby(key).scheduled_headway_trunk.median().rename("planned_hw")
    rows = df[key[:-1]].assign(bin=(df.stop_sec // (BIN_MIN * 60)).astype("Int64"))
    merged = rows.merge(lut.reset_index(), on=key, how="left")
    return pd.Series(merged["planned_hw"].to_numpy(), index=df.index)


def q(s: pd.Series, ps=(0.5, 0.75, 0.9, 0.95, 0.99)) -> dict:
    s = s.dropna()
    return {f"p{int(p*100)}": round(float(s.quantile(p)), 3) for p in ps} | {"n": int(len(s))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2025-02-01")
    ap.add_argument("--end", default="2025-02-28")
    a = ap.parse_args()
    df = load_days(dates_between(a.start, a.end))
    res: dict = {"period": [a.start, a.end], "route": "Red", "rows": int(len(df)),
                 "service_days": int(df.service_date.nunique()), "trips": int(df.groupby("service_date").trip_id.nunique().sum())}

    # ---------- data quality ----------
    cols = ["stop_timestamp", "move_timestamp", "headway_trunk_seconds", "scheduled_headway_trunk",
            "travel_time_seconds", "scheduled_travel_time", "scheduled_departure_time"]
    res["null_rate"] = {c: round(float(df[c].isna().mean()), 4) for c in cols}
    res["added_trip_row_share"] = round(float(df.is_added_trip.mean()), 4)
    late = (df.stop_sec - df.scheduled_departure_time) / 60
    res["lateness_vs_schedule_min_by_trip_type"] = {
        "scheduled_trips": q(late[~df.is_added_trip], (0.05, 0.5, 0.95)),
        "added_trips": q(late[df.is_added_trip], (0.05, 0.5, 0.95)),
    }
    s = df[~df.is_added_trip].assign(late=late).dropna(subset=["late"])
    g = s.groupby(["service_date", "trip_id"]).late
    res["scheduled_trip_lateness_min_first_vs_last_stop"] = {
        "first_stop": q(g.first(), (0.05, 0.5, 0.95)), "last_stop": q(g.last(), (0.05, 0.5, 0.95))}
    term = {"place-alfcl": "Alewife", "place-asmnl": "Ashmont", "place-brntn": "Braintree"}
    res["headway_null_rate_terminals_by_direction"] = {
        f"{term[k[0]]}|{k[1]}": round(float(v), 4)
        for k, v in df[df.parent_station.isin(term)].groupby(["parent_station", "direction"])
        .headway_trunk_seconds.apply(lambda x: x.isna().mean()).items()}
    res["headway_null_rate_non_terminals"] = round(float(df[~df.parent_station.isin(term)].headway_trunk_seconds.isna().mean()), 4)
    res["nonpositive_values"] = {
        "headway_trunk_seconds<=0": int((df.headway_trunk_seconds <= 0).sum()),
        "travel_time_seconds<=0": int((df.travel_time_seconds <= 0).sum()),
    }
    res["stations_seen"] = int(df.parent_station.nunique())
    unknown = sorted(set(df.parent_station) - set(RED_STATIONS))
    res["unknown_stations"] = unknown

    # ---------- (a) headway ----------
    df["planned_hw"] = planned_headway(df)
    ok_lut = df.planned_hw.notna() & df.scheduled_headway_trunk.notna() & ~df.is_added_trip
    absdiff = (df.planned_hw[ok_lut] - df.scheduled_headway_trunk[ok_lut]).abs() / 60
    res["planned_hw_vs_lamp_sched_on_scheduled_trips"] = {
        "share_equal": round(float((absdiff == 0).mean()), 4),
        "abs_diff_min": q(absdiff, (0.5, 0.9, 0.99)),
    }
    res["planned_hw_null_rate"] = round(float(df.planned_hw.isna().mean()), 4)
    hw = df[df.headway_trunk_seconds.notna() & df.planned_hw.notna()].copy()
    hw["ratio"] = hw.headway_trunk_seconds / hw.planned_hw
    hw["excess_min"] = (hw.headway_trunk_seconds - hw.planned_hw) / 60
    res["headway"] = {
        "usable_rows": int(len(hw)),
        "usable_share_of_rows": round(len(hw) / len(df), 4),
        "planned_headway_min": q(hw.planned_hw / 60, (0.1, 0.5, 0.9)),
        "actual_headway_min": q(hw.headway_trunk_seconds / 60),
        "ratio": q(hw.ratio),
        "excess_min": q(hw.excess_min),
        "event_share": {
            **{f"ratio>={k}": round(float((hw.ratio >= k).mean()), 4) for k in (1.5, 2, 3)},
            **{f"excess>={m}min": round(float((hw.excess_min >= m).mean()), 4) for m in (3, 5, 10)},
            "ratio>=2_and_excess>=5min": round(float(((hw.ratio >= 2) & (hw.excess_min >= 5)).mean()), 4),
        },
    }

    # ---------- (b) travel time ----------
    tt = df[df.travel_time_seconds.notna() & df.segment.notna()].copy()
    tt["hour"] = (tt.stop_sec // 3600).astype(int)
    # "usual" = median for (segment, hour, weekday/weekend) within this EDA month.
    # (In the real pipeline this reference would be computed from training data only.)
    tt["wkend"] = tt.service_day.dt.dayofweek >= 5
    tt["usual"] = tt.groupby(["segment", "hour", "wkend"]).travel_time_seconds.transform("median")
    tt["excess_min"] = (tt.travel_time_seconds - tt.usual) / 60
    tt["ratio_sched"] = tt.travel_time_seconds / tt.scheduled_travel_time
    res["travel_time"] = {
        "usable_rows": int(len(tt)),
        "usable_share_of_rows": round(len(tt) / len(df), 4),
        "segments": int(tt.segment.nunique()),
        "actual_segment_time_min": q(tt.travel_time_seconds / 60),
        "scheduled_segment_time_min": q(tt.scheduled_travel_time / 60, (0.1, 0.5, 0.9)),
        "actual_over_scheduled_ratio": q(tt.ratio_sched),
        "share_faster_than_schedule": round(float((tt.ratio_sched < 1).mean()), 4),
        "excess_over_usual_min": q(tt.excess_min),
        "event_share": {f"excess>={m}min": round(float((tt.excess_min >= m).mean()), 4) for m in (1, 2, 3, 5)},
    }

    # ---------- bin-level prevalence + agreement ----------
    def bin_label(frame, flag, name):
        f = frame.assign(bin=(frame.stop_sec // (BIN_MIN * 60)).astype(int), flag=flag)
        return f.groupby(["service_date", "parent_station", "direction_id", "bin"]).flag.max().rename(name)

    la = bin_label(hw, (hw.ratio >= 2) & (hw.excess_min >= 5), "a_hw2x_5min")
    la2 = bin_label(hw, hw.ratio >= 2, "a_hw2x")
    lb = bin_label(tt, tt.excess_min >= 3, "b_tt3min")
    lb5 = bin_label(tt, tt.excess_min >= 5, "b_tt5min")
    bins = pd.concat([la, la2, lb, lb5], axis=1).astype(float)
    both = bins.dropna()
    res["bin_level"] = {
        "bin_minutes": BIN_MIN,
        "n_bins_with_data": int(len(bins)),
        "prevalence": {c: round(float(bins[c].mean()), 4) for c in bins.columns},
        "agreement_on_bins_with_both": {
            "n": int(len(both)),
            "P(b_tt3min | a_hw2x_5min)": round(float(both.b_tt3min[both.a_hw2x_5min == 1].mean()), 4),
            "P(a_hw2x_5min | b_tt3min)": round(float(both.a_hw2x_5min[both.b_tt3min == 1].mean()), 4),
            "jaccard": round(float(((both.a_hw2x_5min == 1) & (both.b_tt3min == 1)).sum()
                                   / ((both.a_hw2x_5min == 1) | (both.b_tt3min == 1)).sum()), 4),
        },
    }
    sens = {}
    for b in (15, 30, 60):
        for k in (1.5, 2, 3):
            f = hw.assign(bin=(hw.stop_sec // (b * 60)).astype(int), flag=(hw.ratio >= k) & (hw.excess_min >= 5))
            sens[f"bin{b}min_ratio>={k}_and_excess>=5min"] = round(
                float(f.groupby(["service_date", "parent_station", "direction_id", "bin"]).flag.max().mean()), 4)
    res["bin_level"]["sensitivity_headway_label"] = sens
    bl = bins.reset_index()
    bl["hour"] = bl.bin * BIN_MIN // 60
    bl["dow"] = pd.to_datetime(bl.service_date.astype(str)).dt.day_name()
    res["prevalence_by_hour"] = {c: bl.groupby("hour")[c].mean().round(3).to_dict() for c in ("a_hw2x_5min", "b_tt3min")}
    res["prevalence_by_dow"] = {c: bl.groupby("dow")[c].mean().round(3).to_dict() for c in ("a_hw2x_5min", "b_tt3min")}
    res["prevalence_by_station"] = {c: bl.groupby("parent_station")[c].mean().rename(RED_STATIONS).round(3).to_dict()
                                    for c in ("a_hw2x_5min", "b_tt3min")}
    by_day = bl.groupby("service_date")[["a_hw2x_5min", "b_tt3min"]].mean()
    res["prevalence_by_day"] = {"describe": {c: q(by_day[c], (0.1, 0.5, 0.9)) for c in by_day},
                                "top5_days_a": by_day.a_hw2x_5min.nlargest(5).round(3).to_dict()}
    kn = bl[bl.parent_station == "place-knncl"]
    res["kendall_mit"] = {"n_bins": int(len(kn)), "prevalence": {c: round(float(kn[c].mean()), 4)
                                                                 for c in ("a_hw2x_5min", "b_tt3min")}}

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"label_candidates_{a.start}_{a.end}.json"
    path.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()

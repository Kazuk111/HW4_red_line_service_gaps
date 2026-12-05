"""Explain test-period failures with MBTA service alerts (post hoc; DECISIONS.md D19).

Matches the stored one-time test predictions (data/processed/test_predictions_<tag>.parquet) to unplanned Red Line
disruption alerts from LAMP's alert archive, and writes results/test_alerts_<tag>.json:
  - how many test bins and gap bins fall during an alert;
  - frozen-threshold metrics with vs without an alert (all bins, gap onsets, "sudden" onsets);
  - model recall by alert cause;
  - concrete examples chosen by fixed rules, and the alerts live on the 10 worst days.
Alerts are never model inputs; no model, threshold or feature is changed.

Usage:
    python -m src.analyze_alerts --tag main
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.analyze_test import KENDALL, METHODS, RESULTS, check_against_test_metrics, load, metrics_for
from src.lamp_io import RED_STATIONS, TZ

ROOT = Path(__file__).resolve().parents[1]
ALERTS_PATH = ROOT / "data" / "raw" / "alerts" / "LAMP_RT_ALERTS.parquet"
GTFS_DIR = ROOT / "data" / "raw" / "gtfs"
BIN_S = 1800

# D19 selection and matching rules (fixed before any alert was matched to a test bin).
DISRUPTION_EFFECTS = {"DELAY", "SHUTTLE", "SUSPENSION", "STATION_CLOSURE"}
MAX_LIVE_H = 48
LEAD_S = 30 * 60
CAUSE_GROUPS = {
    "disabled train": {"DISABLED_TRAIN"},
    "infrastructure": {"SIGNAL_PROBLEM", "SWITCH_PROBLEM", "TRACK_PROBLEM", "POWER_PROBLEM", "SINGLE_TRACKING",
                       "ELECTRICAL_WORK", "TRACK_WORK", "MAINTENANCE", "CONSTRUCTION"},
    "medical emergency": {"MEDICAL_EMERGENCY"},
    "police / fire": {"POLICE_ACTIVITY", "POLICE_ACTION", "FIRE", "FIRE_DEPARTMENT_ACTIVITY"},
    "weather": {"WEATHER"},
}
OTHER_CAUSE = "other / unknown"
VARIANTS = {"primary (station scope, 30-min lead)": ("station", LEAD_S),
            "strict (station scope, no lead)": ("station", 0),
            "line (any Red Line alert, 30-min lead)": ("line", LEAD_S)}

COLUMNS = {"id": "alert_id", "effect_detail": "effect_detail", "cause_detail": "cause_detail",
           "alert_lifecycle": "lifecycle", "header_text.translation.text": "header",
           "created_timestamp": "created", "last_modified_timestamp": "last_modified", "closed_timestamp": "closed",
           "informed_entity.route_id": "route_id", "informed_entity.stop_id": "stop_id"}


def read_red_alerts(path: Path = ALERTS_PATH) -> pd.DataFrame:
    """Read the rows of the alert archive whose informed entity is the Red Line.

    Args:
        path: LAMP_RT_ALERTS.parquet.

    Returns:
        One row per alert version x active period x informed entity, with the columns renamed as in COLUMNS.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m src.download_alerts` first")
    names = set(pq.ParquetFile(path).schema_arrow.names)
    missing = sorted(set(COLUMNS) - names)
    if missing:
        raise ValueError(f"alert archive schema changed; missing columns {missing}")
    t = pq.read_table(path, columns=list(COLUMNS), filters=[("informed_entity.route_id", "=", "Red")])
    return t.to_pandas().rename(columns=COLUMNS)


def cause_group(cause_detail: pd.Series) -> pd.Series:
    """Map MBTA cause_detail codes to the D19 cause groups."""
    lookup = {c: g for g, codes in CAUSE_GROUPS.items() for c in codes}
    return cause_detail.map(lookup).fillna(OTHER_CAUSE)


def stop_to_station(gtfs_dir: Path = GTFS_DIR) -> dict[str, str]:
    """stop_id -> parent station id, from every GTFS stops file on disk (stop ids are stable across years)."""
    files = sorted(gtfs_dir.glob("*/stops.parquet"))
    if not files:
        raise FileNotFoundError(f"no GTFS stops files under {gtfs_dir}; run `python -m src.download_gtfs` first")
    s = pd.concat([pd.read_parquet(f, columns=["stop_id", "parent_station"]) for f in files])
    s = s.dropna().drop_duplicates("stop_id", keep="last")
    return dict(zip(s.stop_id, s.parent_station))


def select_disruptions(raw: pd.DataFrame, stops: dict[str, str],
                       max_live_h: float = MAX_LIVE_H) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the D19 selection rule: one row per unplanned Red Line disruption alert.

    Args:
        raw: Output of read_red_alerts.
        stops: stop_id -> parent station.
        max_live_h: Alerts live longer than this are excluded as standing notices.

    Returns:
        (selected alerts, alerts excluded only because they were live longer than max_live_h). Columns: alert_id,
        created, closed (Unix s), live_h, effect_detail, cause_detail, cause_group, header (first version),
        header_latest, whole_line, stations.
    """
    r = raw.sort_values(["alert_id", "last_modified"], kind="stable")
    first = r.drop_duplicates("alert_id", keep="first").set_index("alert_id")
    last = r.drop_duplicates("alert_id", keep="last").set_index("alert_id")
    g = r.assign(eff=r.effect_detail.isin(DISRUPTION_EFFECTS), no_stop=r.stop_id.isna()).groupby("alert_id")
    a = pd.DataFrame({"created": g.created.min(), "closed": g.closed.max(), "last_modified": g.last_modified.max(),
                      "has_effect": g.eff.any(), "whole_line": g.no_stop.any()})
    a["closed"] = a.closed.fillna(a.last_modified)
    a["effect_detail"] = r[r.effect_detail.isin(DISRUPTION_EFFECTS)].groupby("alert_id").effect_detail \
        .agg(lambda s: "|".join(sorted(s.unique())))
    a["lifecycle_first"] = first.lifecycle
    a["cause_detail"] = last.cause_detail
    a["cause_group"] = cause_group(a.cause_detail)
    a["header"] = first.header.fillna("").str.strip()
    a["header_latest"] = last.header.fillna("").str.strip()  # shown next to the latest cause, for transparency
    a["live_h"] = (a.closed - a.created) / 3600
    a = a[(a.lifecycle_first == "NEW") & a.has_effect]
    st = r[r.alert_id.isin(a.index) & r.stop_id.notna()]
    mapped = st.stop_id.map(lambda s: s if s.startswith("place-") else stops.get(s))
    st = st.assign(station=mapped)
    st = st[st.station.isin(RED_STATIONS)]
    a["stations"] = st.groupby("alert_id").station.agg(lambda s: tuple(sorted(s.unique())))
    a["stations"] = a.stations.apply(lambda x: x if isinstance(x, tuple) else ())
    keep = ["created", "closed", "live_h", "effect_detail", "cause_detail", "cause_group", "header", "header_latest", "whole_line",
            "stations"]
    a = a[keep].reset_index()
    too_long = a.live_h > max_live_h
    return a[~too_long].reset_index(drop=True), a[too_long].reset_index(drop=True)


def bin_window(service_date: pd.Series, bins: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Absolute start and end (Unix s) of each 30-min bin.

    Bins count elapsed seconds from local midnight of the service date, as `dep_sec` does in src.departures, so on
    daylight-saving days the mapping stays consistent with the departures the labels were built from.
    """
    midnight = pd.to_datetime(service_date.astype(str), format="%Y%m%d").dt.tz_localize(TZ)
    t0 = (midnight - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1) + bins.astype("int64") * BIN_S
    t0 = t0.to_numpy(dtype="int64")
    return t0, t0 + BIN_S


def match_bins(df: pd.DataFrame, alerts: pd.DataFrame, lead_s: int, scope: str) -> pd.DataFrame:
    """All (test row, alert) pairs where the alert is live during the bin (D19 rule).

    Args:
        df: Test rows with service_date, bin, parent_station and a 0..n-1 `row` column.
        alerts: Selected alerts (select_disruptions).
        lead_s: Seconds by which each alert's start is moved earlier.
        scope: "station" (alert applies to its informed stations, or all if route-wide) or "line" (all stations).

    Returns:
        Frame with columns row, alert_id, created.
    """
    if scope not in ("station", "line"):
        raise ValueError(f"unknown scope {scope!r}")
    grid = df[["service_date", "bin"]].drop_duplicates().reset_index(drop=True)
    t0, t1 = bin_window(grid.service_date, grid.bin)
    pairs = []
    for a in alerts.itertuples(index=False):
        hit = np.flatnonzero((a.created - lead_s < t1) & (a.closed > t0))
        if len(hit):
            pairs.append(grid.iloc[hit].assign(alert_id=a.alert_id))
    cols = ["row", "alert_id", "created"]
    if not pairs:
        return pd.DataFrame(columns=cols)
    p = pd.concat(pairs, ignore_index=True).merge(alerts[["alert_id", "created", "whole_line", "stations"]],
                                                  on="alert_id")
    if scope == "line":
        p["whole_line"] = True
    rows = df[["row", "service_date", "bin", "parent_station"]]
    whole = rows.merge(p[p.whole_line], on=["service_date", "bin"])
    st = p[~p.whole_line].explode("stations").rename(columns={"stations": "parent_station"}).dropna(
        subset=["parent_station"])
    scoped = rows.merge(st, on=["service_date", "bin", "parent_station"])
    return pd.concat([whole[cols], scoped[cols]], ignore_index=True).drop_duplicates(["row", "alert_id"])


def first_alert(df: pd.DataFrame, pairs: pd.DataFrame) -> pd.Series:
    """Per test row, the matched alert created first (ties: lower id); NaN when no alert matches."""
    first = pairs.sort_values(["created", "alert_id"]).drop_duplicates("row")
    return df.row.map(first.set_index("row").alert_id)


def share(mask: pd.Series) -> float | None:
    return round(float(mask.mean()), 4) if len(mask) else None


def summarize_variant(df: pd.DataFrame, flag: pd.Series, thr: dict) -> dict:
    """Pre-registered D19 summaries for one matching variant."""
    lab = {True: "during alert", False: "no alert"}
    split = lambda d, f: {lab[k]: metrics_for(d[f == k], thr, methods=tuple(METHODS)) for k in (True, False)}
    pos = df.label == 1
    onset, sudden = df.phase == "onset", (df.phase == "onset") & (df.line_gap_share_prev30 == 0)
    return {
        "share_of_test_bins_during_alert": share(flag),
        "share_of_gap_bins_during_alert": share(flag[pos]),
        "share_of_caught_gap_bins_during_alert": share(flag[pos & df.pred]),
        "share_of_missed_gap_bins_during_alert": share(flag[pos & ~df.pred]),
        "share_of_missed_onset_bins_during_alert": share(flag[pos & ~df.pred & onset]),
        "share_of_missed_sudden_onset_bins_during_alert": share(flag[pos & ~df.pred & sudden]),
        "all_bins": split(df, flag),
        "onset_bins": split(df[onset], flag[onset]),
        "sudden_onset_bins": split(df[sudden], flag[sudden]),
    }


def per_alert_table(df: pd.DataFrame, pairs: pd.DataFrame, alerts: pd.DataFrame) -> pd.DataFrame:
    """Counts of matched bins, gaps, caught and missed gaps (all, onsets, Kendall/MIT) for every alert."""
    m = pairs.merge(df[["row", "label", "pred", "phase", "parent_station", "service_date"]], on="row")
    m["pos"] = m.label == 1
    m["tp"] = m.pos & m.pred
    m["onset_pos"] = m.pos & (m.phase == "onset")
    m["onset_fn"] = m.onset_pos & ~m.pred
    m["k_pos"] = m.pos & (m.parent_station == KENDALL)
    m["k_tp"] = m.k_pos & m.pred
    t = m.groupby("alert_id").agg(bins=("row", "size"), gap_bins=("pos", "sum"), caught=("tp", "sum"),
                                  onset_gap_bins=("onset_pos", "sum"), missed_onsets=("onset_fn", "sum"),
                                  kendall_gap_bins=("k_pos", "sum"), kendall_caught=("k_tp", "sum"),
                                  stations_matched=("parent_station", "nunique"), first_day=("service_date", "min"),
                                  last_day=("service_date", "max")).reset_index()
    t["recall"] = (t.caught / t.gap_bins.replace(0, np.nan)).round(4)
    t["onset_recall"] = ((t.onset_gap_bins - t.missed_onsets) / t.onset_gap_bins.replace(0, np.nan)).round(4)
    t["kendall_recall"] = (t.kendall_caught / t.kendall_gap_bins.replace(0, np.nan)).round(4)
    return t.merge(alerts, on="alert_id")


def local(ts: float) -> str:
    return pd.Timestamp(int(ts), unit="s", tz="UTC").tz_convert(TZ).strftime("%Y-%m-%d %H:%M")


def describe(rows: pd.DataFrame, cols: list[str]) -> list[dict]:
    out = rows.assign(created=rows.created.map(local), closed=rows.closed.map(local), live_h=rows.live_h.round(2),
                      whole_line=rows.whole_line.astype(bool),
                      stations=rows.stations.map(lambda s: [RED_STATIONS[x] for x in s]))
    return json.loads(out[cols].to_json(orient="records"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    df, thr = load(args.tag)
    check_against_test_metrics(df, thr, args.tag)
    df = df.reset_index(drop=True)
    df["row"] = np.arange(len(df))
    df["pred"] = df.score_overall >= thr["model"]

    alerts, too_long = select_disruptions(read_red_alerts(), stop_to_station())
    t0, t1 = bin_window(df.service_date, df.bin)
    span = (int(t0.min()), int(t1.max()))
    live = (alerts.created - LEAD_S < span[1]) & (alerts.closed > span[0])
    alerts = alerts[live].reset_index(drop=True)
    too_long = too_long[(too_long.created < span[1]) & (too_long.closed > span[0])]
    meta_path = ALERTS_PATH.with_name("LAMP_RT_ALERTS.meta.json")
    res: dict = {
        "source": {"predictions": f"data/processed/test_predictions_{args.tag}.parquet",
                   "alerts": json.loads(meta_path.read_text()) if meta_path.exists() else None},
        "rules": {"effects": sorted(DISRUPTION_EFFECTS), "first_lifecycle": "NEW", "max_live_h": MAX_LIVE_H,
                  "lead_min": LEAD_S // 60, "cause_groups": {k: sorted(v) for k, v in CAUSE_GROUPS.items()},
                  "variants": {k: {"scope": s, "lead_min": lead // 60} for k, (s, lead) in VARIANTS.items()}},
        "alerts": {"selected_live_in_test_period": int(len(alerts)),
                   "route_wide": int(alerts.whole_line.sum()),
                   "station_scoped_with_no_red_line_station": int((~alerts.whole_line
                                                                   & (alerts.stations.map(len) == 0)).sum()),
                   "by_effect_detail": alerts.effect_detail.value_counts().to_dict(),
                   "by_cause_group": alerts.cause_group.value_counts().to_dict(),
                   "live_h_quantiles": alerts.live_h.quantile([0.1, 0.5, 0.9, 0.99]).round(2).to_dict(),
                   "excluded_live_over_max": describe(too_long, ["alert_id", "created", "closed", "live_h",
                                                                 "cause_detail", "header"])},
    }

    pairs_by_variant = {}
    res["variants"] = {}
    for name, (scope, lead) in VARIANTS.items():
        pairs = match_bins(df, alerts, lead, scope)
        pairs_by_variant[name] = pairs
        flag = df.row.isin(pairs.row)
        res["variants"][name] = summarize_variant(df, flag, thr)

    primary = next(iter(VARIANTS))
    pairs = pairs_by_variant[primary]
    df["alert_id"] = first_alert(df, pairs)
    df = df.merge(alerts[["alert_id", "cause_group"]], on="alert_id", how="left")
    during = df[df.alert_id.notna()]
    res["primary_by_cause_group"] = {
        g: metrics_for(during[during.cause_group == g], thr)
        for g in list(CAUSE_GROUPS) + [OTHER_CAUSE] if (during.cause_group == g).any()}

    table = per_alert_table(df, pairs, alerts)
    cols = ["alert_id", "created", "closed", "live_h", "effect_detail", "cause_detail", "cause_group", "whole_line",
            "stations", "header", "header_latest", "first_day", "last_day"]
    counts = ["bins", "stations_matched", "gap_bins", "caught", "recall", "onset_gap_bins", "missed_onsets", "onset_recall",
              "kendall_gap_bins", "kendall_caught", "kendall_recall"]
    most_missed = table.sort_values(["missed_onsets", "created"], ascending=[False, True]).head(5)
    kendall = table.sort_values(["kendall_gap_bins", "created"], ascending=[False, True]).head(3)
    res["examples"] = {"most_missed_onsets": describe(most_missed, cols + counts),
                       "most_kendall_gap_bins": describe(kendall, cols + counts)}

    day = df.groupby("service_date").agg(base_rate=("label", "mean")).reset_index()
    worst = day.nlargest(10, "base_rate")
    worst_out = []
    for d in worst.itertuples(index=False):
        rows = df[df.service_date == d.service_date]
        lo, hi = bin_window(rows.service_date, rows.bin)
        on_day = alerts[(alerts.created < hi.max()) & (alerts.closed > lo.min())].sort_values("created")
        worst_out.append({"service_date": int(d.service_date), "base_rate": round(float(d.base_rate), 4),
                          "alerts_live": int(len(on_day)),
                          "alerts": describe(on_day, ["created", "live_h", "cause_group", "header"])})
    res["worst_10_days"] = worst_out

    out = RESULTS / f"test_alerts_{args.tag}.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

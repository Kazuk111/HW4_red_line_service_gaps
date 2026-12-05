"""Phase 2: slice the stored one-time test predictions (no model, threshold or feature is changed).

Reads data/processed/test_predictions_<tag>.parquet (written once by src.evaluate_test), joins the test rows of
the feature table for slicing variables, and writes results/test_slices_<tag>.json with:
  - Kendall/MIT by direction and by direction x time band;
  - every station and station-direction (to place Kendall/MIT among the others);
  - failure analysis slices: time band, weekday/weekend, weather conditions, gap onset vs continuation;
  - a per-day table (daily base rate, model recall/precision, daily weather) and the worst days.
The slice definitions (time bands, weather thresholds) are fixed in DECISIONS.md D17 before any slice result was seen.

Usage:
    python -m src.analyze_test --tag main
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.lamp_io import RED_STATIONS
from src.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
PROC, MODELS, RESULTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "results"
WEATHER_CSV = ROOT / "data" / "raw" / "weather" / "open_meteo_boston_hourly.csv"
KENDALL = "place-knncl"
KEYS = ["service_date", "parent_station", "direction_id", "bin"]
DIRECTION = {False: "southbound (to Ashmont/Braintree)", True: "northbound (to Alewife)"}

# Time bands in 30-min bins counted from midnight of the service date (bin 14 = 07:00-07:30). D17.
TIME_BANDS = [("early 05:00-07:00", 0, 14), ("AM peak 07:00-09:30", 14, 19), ("midday 09:30-16:00", 19, 32),
              ("PM peak 16:00-18:30", 32, 37), ("evening 18:30-21:00", 37, 42), ("late 21:00-close", 42, 99)]
# Weather thresholds (D17): Open-Meteo units, hourly values at the bin's hour; daily totals by calendar date.
SNOW_DAY_CM, HEAVY_SNOW_DAY_CM = 2.5, 10.0       # ~1 inch and ~4 inches of snowfall in the day
HEAVY_RAIN_MM_H = 2.5                            # "moderate or heavier" hourly rain
COLD_C, HOT_C = -10.0, 30.0
MAX_MISSING_HEADWAY = 0.5                        # D18 data-quality rule (added after the Park Street finding)

# Scores and their frozen thresholds: (column in the predictions file, key in frozen.json or a fixed value).
METHODS = {"model": ("score_overall", "overall"),
           "since_last_rule": ("score_since_last", "since_last_train_threshold"),
           "historical_rate": ("score_historical", "historical_rate"),
           "persistence": ("score_persistence", 0.5)}


def time_band(bins: pd.Series) -> pd.Series:
    """Map 30-min bin indices to the D17 time-band names.

    Args:
        bins: Bin index (seconds after service-date midnight // 1800).

    Returns:
        Series of band names; raises ValueError for a bin outside every band.
    """
    edges = [lo for _, lo, _ in TIME_BANDS] + [TIME_BANDS[-1][2]]
    names = [n for n, _, _ in TIME_BANDS]
    out = pd.cut(bins, bins=edges, right=False, labels=names)
    if out.isna().any():
        raise ValueError(f"bins outside the time bands: {sorted(bins[out.isna()].unique())}")
    return out.astype(str)


def gap_phase(df: pd.DataFrame) -> pd.Series:
    """For each row, whether its station-direction had a gap in the previous bin of the same service date.

    Uses the previous bin's *label* (outcome), so it is only for after-the-fact analysis, never a feature.

    Args:
        df: Rows with KEYS and 'label'.

    Returns:
        'continuation' (previous bin labelled 1), 'onset' (previous bin labelled 0) or 'no previous bin'.
    """
    prev = df[KEYS + ["label"]].assign(bin=df.bin + 1).rename(columns={"label": "prev_label"})
    m = df[KEYS].merge(prev, on=KEYS, how="left")
    if len(m) != len(df):
        raise ValueError("duplicate keys in the predictions table")
    return pd.Series(np.select([m.prev_label == 1, m.prev_label == 0], ["continuation", "onset"],
                               "no previous bin"), index=df.index)


def daily_weather(path: Path = WEATHER_CSV) -> pd.DataFrame:
    """Daily weather per calendar date from the hourly Open-Meteo file.

    Args:
        path: Hourly CSV written by src.download_weather.

    Returns:
        Frame indexed by service_date (YYYYMMDD int) with snowfall_cm, precip_mm, tmin_c, tmax_c.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m src.download_weather` first")
    w = pd.read_csv(path, parse_dates=["local_time"])
    w["service_date"] = w.local_time.dt.strftime("%Y%m%d").astype(int)
    return w.groupby("service_date").agg(snowfall_cm=("snowfall", "sum"), precip_mm=("precipitation", "sum"),
                                         tmin_c=("temperature_2m", "min"), tmax_c=("temperature_2m", "max"))


def missing_headway_days(dep: pd.DataFrame, max_missing: float = MAX_MISSING_HEADWAY) -> pd.DataFrame:
    """Station-direction-days where LAMP's headway column is missing for most departures (D18).

    The label uses LAMP's `headway_trunk_seconds`; a departure without it can never be flagged, so such days are
    labelled almost all 0 regardless of service. Only departures that have an earlier departure the same day count.

    Args:
        dep: Departures (service_date, parent_station, direction_id, dep_sec, headway_s).
        max_missing: Flag a day when the share of such departures with missing LAMP headway exceeds this.

    Returns:
        Frame of flagged (service_date, parent_station, direction_id, missing_share).
    """
    sd = ["service_date", "parent_station", "direction_id"]
    d = dep.sort_values(sd + ["dep_sec"]).reset_index(drop=True)
    d["m"] = d.headway_s.isna()
    has_prev = d.groupby(sd).dep_sec.diff().notna()
    share = d[has_prev].groupby(sd).m.mean().rename("missing_share").reset_index()
    return share[share.missing_share > max_missing].reset_index(drop=True)


def metrics_for(df: pd.DataFrame, thresholds: dict, methods=("model", "since_last_rule", "historical_rate")) -> dict:
    """Frozen-threshold metrics of several methods on one slice."""
    y = df.label.to_numpy()
    out = {"n": int(len(df)), "positives": int(y.sum()), "base_rate": round(float(y.mean()), 4) if len(df) else None}
    for m in methods:
        col = METHODS[m][0]
        r = evaluate(y, df[col].to_numpy(), thresholds[m])
        out[m] = {k: r[k] for k in ("precision", "recall", "f1", "pr_auc", "tp", "fp", "fn")}
    return out


def by(df: pd.DataFrame, col: str, thresholds: dict, order=None, **kw) -> dict:
    keys = order if order is not None else sorted(df[col].unique())
    return {str(k): metrics_for(df[df[col] == k], thresholds, **kw) for k in keys if (df[col] == k).any()}


def load(tag: str) -> tuple[pd.DataFrame, dict]:
    pred_path = PROC / f"test_predictions_{tag}.parquet"
    if not pred_path.exists():
        raise FileNotFoundError(f"{pred_path} missing; the one-time test run (`python -m src.evaluate_test`) comes first")
    pred = pd.read_parquet(pred_path)
    frozen = json.loads((MODELS / tag / "frozen.json").read_text())
    thresholds = {m: (frozen[k]["threshold"] if isinstance(k, str) else k) for m, (_, k) in METHODS.items()}
    feats = pd.read_parquet(PROC / "dataset.parquet", filters=[("split", "==", "test")],
                            columns=KEYS + ["label", "station_dir", "dow", "is_weekend", "is_holiday", "planned_hw_min",
                                            "temperature_2m", "precipitation", "snowfall", "snowfall_24h",
                                            "gap_prev30", "line_gap_share_prev30"])
    df = pred.merge(feats, on=KEYS, how="left", validate="one_to_one", suffixes=("", "_feat"))
    if df.label_feat.isna().any() or (df.label != df.label_feat).any():
        raise ValueError("predictions and feature table disagree; was dataset.parquet rebuilt after the test run?")
    df = df.drop(columns="label_feat")
    df["station"] = df.parent_station.map(RED_STATIONS)
    df["direction"] = df.direction_id.map(DIRECTION)
    df["time_band"] = time_band(df.bin)
    df["phase"] = gap_phase(df)
    return df, thresholds


def check_against_test_metrics(df: pd.DataFrame, thresholds: dict, tag: str) -> None:
    """Recomputed overall metrics must equal the stored one-time test result exactly."""
    stored = json.loads((RESULTS / f"test_metrics_{tag}.json").read_text())
    mine = evaluate(df.label.to_numpy(), df.score_overall.to_numpy(), thresholds["model"])
    ref = stored["models"]["overall"]
    diff = {k: (mine[k], ref[k]) for k in ("tp", "fp", "fn", "tn", "pr_auc", "f1") if mine[k] != ref[k]}
    if diff:
        raise ValueError(f"recomputed test metrics differ from test_metrics_{tag}.json: {diff}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    df, thr = load(a.tag)
    check_against_test_metrics(df, thr, a.tag)
    bands = [n for n, _, _ in TIME_BANDS]
    res: dict = {"source": f"data/processed/test_predictions_{a.tag}.parquet", "thresholds": thr,
                 "slice_definitions": {"time_bands": {n: [lo, hi] for n, lo, hi in TIME_BANDS},
                                       "snow_day_cm": SNOW_DAY_CM, "heavy_snow_day_cm": HEAVY_SNOW_DAY_CM,
                                       "heavy_rain_mm_per_h": HEAVY_RAIN_MM_H, "cold_c": COLD_C, "hot_c": HOT_C},
                 "overall": metrics_for(df, thr, methods=tuple(METHODS))}

    # ---- data quality (D18): days whose labels are unreliable because LAMP headways are missing ----
    bad = missing_headway_days(pd.read_parquet(PROC / "red_departures.parquet"))
    split = np.select([bad.service_date <= 20250531, bad.service_date <= 20251130], ["train", "val"], "test")
    bad_summary = bad.assign(split=split, station=bad.parent_station.map(RED_STATIONS),
                             direction=bad.direction_id.map(DIRECTION)) \
        .groupby(["split", "station", "direction"]).service_date.agg(["size", "min", "max"]).reset_index()
    flagged = df.merge(bad[["service_date", "parent_station", "direction_id"]].assign(flag=1),
                       on=["service_date", "parent_station", "direction_id"], how="left").flag.fillna(0).astype(bool)
    flagged.index = df.index
    res["data_quality"] = {
        "rule": f"station-direction-days with LAMP headway missing for > {MAX_MISSING_HEADWAY:.0%} of departures",
        "flagged_station_direction_days": bad_summary.rename(columns={"size": "days", "min": "first", "max": "last"})
                                                     .to_dict(orient="records"),
        "test_rows_flagged": int(flagged.sum()),
        "test_flagged_rows_metrics": metrics_for(df[flagged], thr),
        "test_excluding_flagged": metrics_for(df[~flagged], thr, methods=tuple(METHODS))}
    df["dq_flag"] = flagged

    # ---- Kendall/MIT ----
    k = df[df.parent_station == KENDALL]
    kd = {"all": metrics_for(k, thr, methods=tuple(METHODS)),
          "by_direction": by(k, "direction", thr, methods=tuple(METHODS)),
          "by_direction_x_time_band": {d: by(k[k.direction == d], "time_band", thr, order=bands)
                                       for d in DIRECTION.values()},
          "planned_headway_min_median": {d: {b: round(float(g.planned_hw_min.median()), 2)
                                             for b, g in k[k.direction == d].groupby("time_band")}
                                         for d in DIRECTION.values()},
          "by_direction_x_phase": {d: by(k[k.direction == d], "phase", thr) for d in DIRECTION.values()}}
    sub = k[k.gap_in_progress == 0]
    kd["gap_not_in_progress_by_direction"] = by(sub, "direction", thr)
    res["kendall_mit"] = kd

    # ---- stations (ordered along the line) ----
    order = list(RED_STATIONS.values())
    res["by_station"] = by(df, "station", thr, order=order)
    sd = {}
    for (st, d), g in df.groupby(["station", "direction"]):
        r = metrics_for(g, thr)
        r["pr_auc_lift"] = round(r["model"]["pr_auc"] / r["base_rate"], 3) if r["base_rate"] else None
        if g.dq_flag.any():
            r["excluding_dq_flagged_days"] = metrics_for(g[~g.dq_flag], thr)
        sd[f"{st} | {d}"] = r
    res["by_station_direction"] = sd
    ranked = sorted(sd, key=lambda s: sd[s]["model"]["pr_auc"], reverse=True)
    res["station_direction_rank_by_model_pr_auc"] = {s: i + 1 for i, s in enumerate(ranked)}

    # ---- failure analysis slices (all stations) ----
    dw = daily_weather()
    df = df.merge(dw, left_on="service_date", right_index=True, how="left")
    df["day_type"] = np.where(df.is_holiday == 1, "holiday", np.where(df.is_weekend == 1, "weekend", "weekday"))
    df["snow_day"] = pd.cut(df.snowfall_cm, [-np.inf, 0, SNOW_DAY_CM, HEAVY_SNOW_DAY_CM, np.inf], right=False,
                            labels=["no snow", f"<{SNOW_DAY_CM} cm", f"{SNOW_DAY_CM}-{HEAVY_SNOW_DAY_CM} cm",
                                    f">={HEAVY_SNOW_DAY_CM} cm"]).astype(str)
    df.loc[df.snowfall_cm == 0, "snow_day"] = "no snow"
    df["rain_now"] = np.where(df.precipitation >= HEAVY_RAIN_MM_H, f">={HEAVY_RAIN_MM_H} mm/h", "less")
    df["temp_now"] = np.select([df.temperature_2m <= COLD_C, df.temperature_2m >= HOT_C],
                               [f"<={COLD_C} C", f">={HOT_C} C"], "between")
    df.loc[df.temperature_2m.isna(), ["rain_now", "temp_now"]] = "weather missing"
    fa = {"by_time_band": by(df, "time_band", thr, order=bands),
          "by_day_type": by(df, "day_type", thr),
          "by_daily_snowfall": by(df, "snow_day", thr),
          "days_per_snow_class": df.groupby("snow_day").service_date.nunique().astype(int).to_dict(),
          "by_hourly_rain": by(df, "rain_now", thr),
          "by_temperature": by(df, "temp_now", thr),
          "by_phase": by(df, "phase", thr),
          "gap_in_progress_by_phase": df.groupby("phase").gap_in_progress.mean().round(4).to_dict()}
    on = df[df.phase == "onset"]
    on_band = pd.cut(on.line_gap_share_prev30, [-np.inf, 0, 0.1, np.inf], right=True,
                     labels=["0", "(0, 0.1]", ">0.1"]).astype(str)
    fa["onset_by_line_gap_share_prev30"] = by(on.assign(line_band=on_band), "line_band", thr)
    pos = df[df.label == 1]
    missed = pos[pos.score_overall < thr["model"]]
    fa["missed_positives"] = {"n": int(len(missed)),
                              "share_by_phase": missed.phase.value_counts(normalize=True).round(4).to_dict(),
                              "share_of_all_positives_by_phase": pos.phase.value_counts(normalize=True).round(4).to_dict()}
    res["failure_analysis"] = fa

    # ---- per-day table ----
    df["pred"] = (df.score_overall >= thr["model"]).astype(int)
    day = df.groupby("service_date").agg(n=("label", "size"), positives=("label", "sum"), base_rate=("label", "mean"),
                                         tp=("pred", lambda s: int((s & df.loc[s.index, "label"]).sum())),
                                         predicted=("pred", "sum"),
                                         line_gap_share_mean=("line_gap_share_prev30", "mean")).reset_index()
    day["recall"] = day.tp / day.positives.replace(0, np.nan)
    day["precision"] = day.tp / day.predicted.replace(0, np.nan)
    day = day.merge(dw, left_on="service_date", right_index=True, how="left")
    day["dow"] = pd.to_datetime(day.service_date.astype(str)).dt.day_name()
    day = day.round(4)
    day.to_csv(RESULTS / f"test_days_{a.tag}.csv", index=False)
    res["days"] = {"n_days": int(len(day)),
                   "daily_base_rate_quantiles": day.base_rate.quantile([0.1, 0.5, 0.9]).round(4).to_dict(),
                   "worst_10_by_base_rate": day.nlargest(10, "base_rate").to_dict(orient="records"),
                   "snowiest_5": day.nlargest(5, "snowfall_cm").to_dict(orient="records"),
                   "lowest_recall_10_among_days_with_200plus_gaps":
                       day[day.positives >= 200].nsmallest(10, "recall").to_dict(orient="records"),
                   "holidays": day[day.service_date.isin(df.loc[df.is_holiday == 1, "service_date"])]
                       .to_dict(orient="records")}
    (RESULTS / f"test_slices_{a.tag}.json").write_text(json.dumps(res, indent=2, default=str))
    print(f"wrote results/test_slices_{a.tag}.json and results/test_days_{a.tag}.csv")


if __name__ == "__main__":
    main()

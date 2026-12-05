"""Explicit leakage checks on the real dataset. Writes results/leak_checks.json.

1. Splits are chronological and disjoint.
2. Future-truncation: for random (training day, bin start t), recomputing lag features after deleting every departure
   at or after t gives identical values.
3. Weather used for a bin is time-stamped at or before the bin start.
4. Feature lists contain no outcome or identifier columns.
Test-split labels are not read.

Usage:
    python -m src.leak_checks --samples 40
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import BIN_SEC, LAG_FEATURES, SD, bin_aggregates, flag_departures, lag_features
from src.train import FEATURE_SETS, FORBIDDEN

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"


def _lags(dep_raw: pd.DataFrame, pb: pd.DataFrame) -> pd.DataFrame:
    dep = flag_departures(dep_raw, pb)
    rows = pb[SD + ["bin", "planned_hw_s"]]
    return lag_features(rows, dep, bin_aggregates(dep), pb).set_index(SD + ["bin"])[LAG_FEATURES].sort_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=40)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out: dict = {}

    ds = pd.read_parquet(PROC / "dataset.parquet", columns=["service_date", "bin", "split", "wx_time", "temperature_2m"])
    rng_by_split = ds.groupby("split").service_date.agg(["min", "max"])
    out["split_date_ranges"] = rng_by_split.astype(int).to_dict(orient="index")
    order = ["train", "val", "test"]
    out["splits_chronological_and_disjoint"] = bool(all(
        rng_by_split.loc[a_, "max"] < rng_by_split.loc[b_, "min"] for a_, b_ in zip(order, order[1:])))

    start = pd.to_datetime(ds.service_date.astype(str), format="%Y%m%d") + pd.to_timedelta(ds.bin * BIN_SEC, unit="s")
    out["weather_rows_after_bin_start"] = int((ds.wx_time > start).sum())
    out["weather_values_missing_rows"] = int(ds.temperature_2m.isna().sum())  # after the downloaded range or DST gaps

    out["forbidden_columns_in_features"] = {k: sorted(FORBIDDEN & set(v)) for k, v in FEATURE_SETS.items()}

    dep = pd.read_parquet(PROC / "red_departures.parquet")
    pb = pd.read_parquet(PROC / "planned_bins.parquet")
    train_days = sorted(ds.service_date[ds.split == "train"].unique())
    mism, checked = [], 0
    for day in rng.choice(train_days, size=min(a.samples, len(train_days)), replace=False):
        d_dep, d_pb = dep[dep.service_date == day], pb[pb.service_date == day]
        b = int(rng.choice(d_pb.bin.unique()[1:]))
        full = _lags(d_dep, d_pb).xs(b, level="bin")
        trunc = _lags(d_dep[d_dep.dep_sec < b * BIN_SEC], d_pb).xs(b, level="bin")
        checked += len(full)
        try:
            pd.testing.assert_frame_equal(full, trunc, check_dtype=False)
        except AssertionError:
            mism.append({"service_date": int(day), "bin": b})
    out["future_truncation"] = {"days_sampled": min(a.samples, len(train_days)), "station_dir_rows_compared": checked,
                                "mismatches": mism}
    out["fit_on_train_only"] = ("Scalers, imputers, encoders and the historical-rate table are fitted inside "
                                "src.train on the training split only; thresholds are chosen on validation.")
    out["all_passed"] = (out["splits_chronological_and_disjoint"] and out["weather_rows_after_bin_start"] == 0
                         and not any(out["forbidden_columns_in_features"].values()) and not mism)
    p = ROOT / "results" / "leak_checks.json"
    p.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

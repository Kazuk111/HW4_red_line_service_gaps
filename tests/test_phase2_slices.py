"""Phase 2 slicing helpers: time bands, gap phase (previous-bin label), missing-headway data-quality rule."""

import numpy as np
import pandas as pd
import pytest

from src.analyze_test import gap_phase, missing_headway_days, time_band


def test_time_band_edges():
    bins = pd.Series([10, 13, 14, 18, 19, 31, 32, 36, 37, 41, 42, 55])
    assert time_band(bins).tolist() == [
        "early 05:00-07:00", "early 05:00-07:00", "AM peak 07:00-09:30", "AM peak 07:00-09:30",
        "midday 09:30-16:00", "midday 09:30-16:00", "PM peak 16:00-18:30", "PM peak 16:00-18:30",
        "evening 18:30-21:00", "evening 18:30-21:00", "late 21:00-close", "late 21:00-close"]


def test_time_band_rejects_unknown_bin():
    with pytest.raises(ValueError):
        time_band(pd.Series([120]))


def test_gap_phase_uses_previous_bin_of_same_station_direction_day():
    df = pd.DataFrame({
        "service_date": [1, 1, 1, 1, 1, 2],
        "parent_station": ["a", "a", "a", "a", "b", "a"],
        "direction_id": [False] * 6,
        "bin": [10, 11, 12, 14, 11, 11],
        "label": [0, 1, 1, 1, 1, 0],
    })
    # bin 14 has no bin-13 row (excluded bin) -> no previous bin; station b and day 2 are separate series.
    assert gap_phase(df).tolist() == ["no previous bin", "onset", "continuation", "no previous bin",
                                      "no previous bin", "no previous bin"]


def test_missing_headway_days_flags_only_days_with_mostly_missing_headway():
    def day(date, headways):
        n = len(headways)
        return pd.DataFrame({"service_date": date, "parent_station": "p", "direction_id": False,
                             "dep_sec": np.arange(n) * 300.0, "headway_s": headways})
    ok = day(1, [np.nan, 300, 300, 300])          # first departure of the day never has a headway
    broken = day(2, [np.nan, np.nan, np.nan, 300])  # 2 of 3 later departures missing
    out = missing_headway_days(pd.concat([ok, broken]))
    assert out.service_date.tolist() == [2]
    assert out.missing_share.iloc[0] == pytest.approx(2 / 3)

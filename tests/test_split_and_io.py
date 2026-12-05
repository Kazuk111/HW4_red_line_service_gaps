"""Time split, schema checks, GTFS parsing, download error handling, metrics."""

import numpy as np
import pandas as pd
import pytest
import requests

from src import download_lamp
from src.dataset import SPLITS, assign_split
from src.departures import departures_from_frame
from src.lamp_io import SchemaError, check_schema
from src.metrics import best_f1_threshold, evaluate
from src.schedule import gtfs_time_to_sec


def test_splits_are_chronological_and_disjoint():
    ranges = [SPLITS[k] for k in ("train", "val", "test")]
    for (lo, hi) in ranges:
        assert lo <= hi
    for (a_lo, a_hi), (b_lo, b_hi) in zip(ranges, ranges[1:]):
        assert a_hi < b_lo
    d = pd.Series([20240101, 20250531, 20250601, 20251130, 20251201, 20261130, 20231231])
    assert assign_split(d).tolist()[:6] == ["train", "train", "val", "val", "test", "test"]
    assert pd.isna(assign_split(d).iloc[6])


def test_check_schema_reports_missing_columns():
    with pytest.raises(SchemaError, match="headway_trunk_seconds"):
        check_schema(pd.DataFrame({"service_date": [1]}), "x.parquet")


def test_unknown_station_is_rejected():
    raw = pd.DataFrame({"service_date": [20250203], "trunk_route_id": ["Red"], "trip_id": ["a"],
                        "direction_id": [True], "stop_sequence": [1], "parent_station": ["place-nowhere"],
                        "move_timestamp": [np.nan], "stop_timestamp": [1738580000.0],
                        "dwell_time_seconds": [30.0], "headway_trunk_seconds": [300.0]})
    with pytest.raises(ValueError, match="Unknown Red Line parent_station"):
        departures_from_frame(raw)


def test_gtfs_times_past_midnight():
    assert gtfs_time_to_sec(pd.Series(["05:16:00", "25:10:30"])).tolist() == [18960, 90630]


def test_fetch_retries_then_succeeds(monkeypatch):
    calls = {"n": 0}

    class Resp:
        status_code, content = 200, b"PAR1ok"
        def raise_for_status(self):
            pass

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.ConnectionError("network down")
        return Resp()

    monkeypatch.setattr(download_lamp.requests, "get", flaky)
    monkeypatch.setattr(download_lamp.time, "sleep", lambda s: None)
    assert download_lamp.fetch("http://x", retries=4) == b"PAR1ok"
    assert calls["n"] == 3


def test_fetch_404_fails_fast(monkeypatch):
    class Resp:
        status_code = 404
    monkeypatch.setattr(download_lamp.requests, "get", lambda *a, **k: Resp())
    with pytest.raises(download_lamp.DownloadError, match="404"):
        download_lamp.fetch("http://x")


def test_date_not_in_index():
    with pytest.raises(download_lamp.DownloadError, match="not listed"):
        download_lamp.download_date("2099-01-01", {"2025-01-01": {}}, None)


def test_metrics_and_threshold():
    y = np.array([0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.8, 0.7, 0.3, 0.9])
    t = best_f1_threshold(y, s)
    m = evaluate(y, s, t)
    assert m["f1"] == 1.0 and m["tp"] == 3 and m["fp"] == 0
    with pytest.raises(ValueError):
        best_f1_threshold(np.array([0, 0]), np.array([0.1, np.nan]))


def test_pickled_objects_live_in_an_importable_module():
    """Models saved by `python -m src.train` must be loadable from other scripts (not pickled as __main__.X)."""
    from src.models import HistoricalRate, log1p_clip
    from src.train import make_logreg
    assert HistoricalRate.__module__ == "src.models" and log1p_clip.__module__ == "src.models"
    ft = make_logreg(["precipitation"], None).named_steps["pre"].transformers[1][1].steps[1][1]
    assert ft.func.__module__ == "src.models"

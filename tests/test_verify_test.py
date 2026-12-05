"""The committed test predictions reproduce every stored test metric (no model is run)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from src.verify_test import differences, recompute

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data" / "processed" / "test_predictions_main.parquet"
RES = ROOT / "results" / "test_metrics_main.json"


def test_differences_reports_changed_values():
    assert differences({"a": {"f1": 0.5}}, {"a": {"f1": 0.5, "model_file": "x"}}) == []
    assert differences({"a": {"f1": 0.6}}, {"a": {"f1": 0.5}}) == ["a.f1: recomputed 0.6 vs stored 0.5"]


@pytest.mark.skipif(not (PRED.exists() and RES.exists()), reason="test predictions not present")
def test_stored_predictions_reproduce_test_metrics():
    stored = json.loads(RES.read_text())
    assert differences(recompute(pd.read_parquet(PRED), stored), stored) == []

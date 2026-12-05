"""Recompute every test metric from the stored test predictions and compare with results/test_metrics_<tag>.json.

Needs only files that are in the repository (data/processed/test_predictions_<tag>.parquet and the results JSON), so
the headline numbers can be checked without downloading the raw data. It reads the scores written once by
src.evaluate_test; it does not load or run any model, so it does not score the test set again.

Usage:
    python -m src.verify_test --tag main
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
PROC, RESULTS = ROOT / "data" / "processed", ROOT / "results"

# result key -> column of the predictions file (None: the always-"no gap" baseline, score 0 everywhere)
BASELINE_SCORES = {"always_no_delay": None, "historical_rate_bin_x_dow": "score_historical",
                   "persistence_prev30": "score_persistence", "gap_in_progress_rule": "gap_in_progress",
                   "since_last_train_threshold": "score_since_last"}
MODEL_KEYS = ["logreg_full", "logreg_nolag", "hgb_full", "hgb_nolag", "overall"]


def score_of(p: pd.DataFrame, col: str | None) -> np.ndarray:
    return np.zeros(len(p)) if col is None else p[col].to_numpy()


def recompute(p: pd.DataFrame, stored: dict) -> dict:
    """Recompute the result dict of src.evaluate_test from the predictions table, using the stored thresholds."""
    y = p.label.to_numpy()
    out: dict = {"baselines": {}, "models": {}}
    for key, col in BASELINE_SCORES.items():
        out["baselines"][key] = evaluate(y, score_of(p, col), stored["baselines"][key]["threshold"])
    for key in MODEL_KEYS:
        out["models"][key] = evaluate(y, score_of(p, f"score_{key}"), stored["models"][key]["threshold"])
    sub = p.gap_in_progress.to_numpy() == 0
    ss = stored["subset_gap_not_in_progress"]
    out["subset_gap_not_in_progress"] = {"n": int(sub.sum()), "base_rate": round(float(y[sub].mean()), 4)}
    for key, sv in ss.items():
        if key in ("n", "base_rate"):
            continue
        col = BASELINE_SCORES.get(key, f"score_{key}")
        out["subset_gap_not_in_progress"][key] = evaluate(y[sub], score_of(p, col)[sub], sv["threshold"])
    return out


def differences(new: dict, old: dict, path: str = "") -> list[str]:
    """List every value that differs; `model_file` names are not recomputed and are skipped."""
    diffs = []
    for k, v in new.items():
        where = f"{path}.{k}" if path else k
        if k not in old:
            diffs.append(f"{where}: missing in stored results")
        elif isinstance(v, dict):
            diffs += differences(v, old[k], where)
        elif v != old[k]:
            diffs.append(f"{where}: recomputed {v} vs stored {old[k]}")
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    pred_path = PROC / f"test_predictions_{a.tag}.parquet"
    res_path = RESULTS / f"test_metrics_{a.tag}.json"
    for f in (pred_path, res_path):
        if not f.exists():
            raise FileNotFoundError(f"{f.relative_to(ROOT)} missing")
    p = pd.read_parquet(pred_path)
    stored = json.loads(res_path.read_text())
    if len(p) != stored["test_rows"]:
        raise ValueError(f"predictions have {len(p)} rows, results say {stored['test_rows']}")
    diffs = differences(recompute(p, stored), stored)
    if diffs:
        print("MISMATCH:\n  " + "\n  ".join(diffs))
        sys.exit(1)
    n = sum(1 for _ in stored["baselines"]) + len(MODEL_KEYS) + len(stored["subset_gap_not_in_progress"]) - 2
    print(f"OK: {n} methods x all metrics recomputed from {pred_path.relative_to(ROOT)} match {res_path.name}")


if __name__ == "__main__":
    main()

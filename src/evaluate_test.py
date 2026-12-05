"""Final, one-time evaluation of the frozen models on the test split (DECISIONS.md D9).

Reads models/frozen.json written by src.train (model files and validation-chosen thresholds), scores the test split,
and writes results/test_metrics.json and data/processed/test_predictions.parquet (scores are kept so later failure
analysis can slice them without re-running anything). Refuses to overwrite an earlier test run unless --force,
so the test set is not used for iterative tuning.

Usage:
    python -m src.evaluate_test
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.metrics import evaluate
from src.models import HistoricalRate, gap_in_progress, since_last_score  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
MODELS, PROC, RESULTS = ROOT / "models", ROOT / "data" / "processed", ROOT / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing test evaluation")
    ap.add_argument("--tag", default="main", help="which models/<tag>/ run to evaluate (chosen on validation)")
    ap.add_argument("--dry-run-on-val", action="store_true",
                    help="run this exact code path on the VALIDATION split (to catch bugs without touching test)")
    a = ap.parse_args()
    models_dir = MODELS / a.tag
    split = "val" if a.dry_run_on_val else "test"
    out_path = RESULTS / (f"dryrun_val_metrics_{a.tag}.json" if a.dry_run_on_val else f"test_metrics_{a.tag}.json")
    if out_path.exists() and not a.force and not a.dry_run_on_val:
        raise SystemExit(f"{out_path} already exists: the test set has been evaluated. Use --force only to "
                         f"reproduce the same frozen models, never to tune.")
    frozen = json.loads((models_dir / "frozen.json").read_text())
    test = pd.read_parquet(PROC / "dataset.parquet", filters=[("split", "==", split)])
    if test.empty:
        raise ValueError(f"no {split} rows in dataset.parquet")
    y = test.label.to_numpy()
    res = {"evaluated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "test_rows": len(test), "test_dates": [int(test.service_date.min()), int(test.service_date.max())],
           "baselines": {}, "models": {}}
    preds = test[["service_date", "parent_station", "direction_id", "bin", "label"]].copy()

    res["baselines"]["always_no_delay"] = evaluate(y, np.zeros(len(y)), 0.5)
    hist = joblib.load(models_dir / frozen["historical_rate"]["model_file"])
    s = hist.score(test)
    res["baselines"]["historical_rate_bin_x_dow"] = evaluate(y, s, frozen["historical_rate"]["threshold"])
    res["baselines"]["persistence_prev30"] = evaluate(y, test.gap_prev30.to_numpy(), 0.5)
    gip = gap_in_progress(test)
    res["baselines"]["gap_in_progress_rule"] = evaluate(y, gip, 0.5)
    sl = since_last_score(test)
    res["baselines"]["since_last_train_threshold"] = evaluate(y, sl, frozen["since_last_train_threshold"]["threshold"])
    preds["score_historical"] = s
    preds["score_persistence"] = test.gap_prev30.to_numpy()
    preds["score_since_last"] = sl
    preds["gap_in_progress"] = gip

    for key, spec in frozen.items():
        if key in ("historical_rate", "since_last_train_threshold"):
            continue
        model = joblib.load(models_dir / spec["model_file"])
        score = model.predict_proba(test[spec["features"]])[:, 1]
        res["models"][key] = {"model_file": spec["model_file"], **evaluate(y, score, spec["threshold"])}
        preds[f"score_{key}"] = score
    sub = gip == 0
    res["subset_gap_not_in_progress"] = {"n": int(sub.sum()), "base_rate": round(float(y[sub].mean()), 4),
        "historical_rate_bin_x_dow": evaluate(y[sub], s[sub], frozen["historical_rate"]["threshold"]),
        "since_last_train_threshold": evaluate(y[sub], sl[sub], frozen["since_last_train_threshold"]["threshold"]),
        **{k: evaluate(y[sub], preds[f"score_{k}"].to_numpy()[sub], frozen[k]["threshold"])
           for k in ("hgb_full", "logreg_full", "hgb_nolag", "overall")}}
    out_path.write_text(json.dumps(res, indent=2))
    if not a.dry_run_on_val:
        preds.to_parquet(PROC / f"test_predictions_{a.tag}.parquet", index=False)
        print(json.dumps(res, indent=2))
    else:
        print(f"dry run on validation written to {out_path}")


if __name__ == "__main__":
    main()

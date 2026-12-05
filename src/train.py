"""Train baselines and models on the training split, select on the validation split.

The test split is NOT read here. Model choice, hyper-parameters and the decision threshold are frozen on
validation and saved to models/; src.evaluate_test applies them to the test split once (DECISIONS.md D9).

Usage:
    python -m src.train
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from src.dataset import (CALENDAR_FEATURES, LAG_FEATURES, SCHEDULE_FEATURES, SPLITS, WEATHER_FEATURES)
from src.metrics import best_f1_threshold, evaluate
from src.models import HistoricalRate, gap_in_progress, log1p_clip, since_last_score

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SEED = 0

FEATURE_SETS = {
    "full": CALENDAR_FEATURES + SCHEDULE_FEATURES + WEATHER_FEATURES + LAG_FEATURES,
    "nolag": CALENDAR_FEATURES + SCHEDULE_FEATURES + WEATHER_FEATURES,
}
ONEHOT = ["station_dir", "bin", "dow", "month"]
SKEWED = ["precipitation", "rain", "snowfall", "snow_depth", "precip_3h", "snowfall_24h",
          "since_last_dep_min", "since_last_ratio", "maxratio_prev30"]
FORBIDDEN = {"label", "split", "service_date", "n_dep", "any_flag", "max_ratio", "wx_time", "planned_hw_s"}


def make_logreg(features: list[str], class_weight) -> Pipeline:
    oh = [f for f in ONEHOT if f in features]
    sk = [f for f in features if f in SKEWED]
    num = [f for f in features if f not in oh and f not in sk]
    pre = ColumnTransformer([
        ("oh", OneHotEncoder(handle_unknown="ignore"), oh),
        ("sk", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             FunctionTransformer(log1p_clip), StandardScaler()), sk),
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=1.0, max_iter=3000, class_weight=class_weight))])


def make_hgb(features: list[str], class_weight, max_leaf_nodes: int, max_iter: int) -> Pipeline:
    rest = [f for f in features if f != "station_dir"]
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["station_dir"]),
        ("rest", "passthrough", rest),
    ])
    clf = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=max_iter, max_leaf_nodes=max_leaf_nodes,
                                         categorical_features=[0], early_stopping=False, class_weight=class_weight,
                                         random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def model_grid() -> list[dict]:
    grid = []
    for fs in FEATURE_SETS:
        for cw in (None, "balanced"):
            grid.append({"family": "logreg", "features": fs, "class_weight": cw})
            for leaves in (31, 63):
                grid.append({"family": "hgb", "features": fs, "class_weight": cw, "max_leaf_nodes": leaves, "max_iter": 300})
    return grid


def build_model(cfg: dict) -> Pipeline:
    feats = FEATURE_SETS[cfg["features"]]
    if cfg["family"] == "logreg":
        return make_logreg(feats, cfg["class_weight"])
    return make_hgb(feats, cfg["class_weight"], cfg["max_leaf_nodes"], cfg["max_iter"])


def cfg_name(cfg: dict) -> str:
    extra = f"_leaves{cfg['max_leaf_nodes']}" if cfg["family"] == "hgb" else ""
    return f"{cfg['family']}_{cfg['features']}_cw-{cfg['class_weight'] or 'none'}{extra}"


def load_dev() -> tuple[pd.DataFrame, pd.DataFrame]:
    path = PROC / "dataset.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m src.dataset` first")
    df = pd.read_parquet(path, filters=[("split", "in", ["train", "val"])])  # test rows are never loaded here
    train, val = df[df.split == "train"], df[df.split == "val"]
    if train.empty or val.empty:
        raise ValueError(f"empty split: train={len(train)}, val={len(val)}; check the date range of the dataset")
    # Leak checks: chronological, non-overlapping splits; no outcome columns among features.
    assert train.service_date.max() < val.service_date.min(), "train and validation dates overlap"
    assert val.service_date.max() <= SPLITS["val"][1] < SPLITS["test"][0]
    for fs, cols in FEATURE_SETS.items():
        bad = FORBIDDEN & set(cols)
        assert not bad, f"feature set {fs} contains outcome/ID columns {bad}"
    return train, val


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-start", type=int, default=SPLITS["train"][0],
                    help="first training service date (YYYYMMDD); default is the D9 split")
    ap.add_argument("--tag", default="main", help="name for this run's models/ subfolder and results file")
    args = ap.parse_args()
    global MODELS
    MODELS = ROOT / "models" / args.tag
    train, val = load_dev()
    train = train[train.service_date >= args.train_start]
    if train.empty:
        raise ValueError(f"no training rows on/after {args.train_start}")
    print(f"train {len(train):,} rows ({train.service_date.min()}..{train.service_date.max()}), "
          f"val {len(val):,} rows ({val.service_date.min()}..{val.service_date.max()})")
    ytr, yva = train.label.to_numpy(), val.label.to_numpy()
    results: dict = {"train_rows": len(train), "val_rows": len(val),
                     "train_base_rate": round(float(ytr.mean()), 4), "val_base_rate": round(float(yva.mean()), 4),
                     "baselines": {}, "models": {}}
    results["train_start"] = args.train_start
    MODELS.mkdir(parents=True, exist_ok=True)

    # ---- non-AI baselines (thresholds also chosen on validation) ----
    results["baselines"]["always_no_delay"] = evaluate(yva, np.zeros(len(yva)), 0.5)
    hist = HistoricalRate().fit(train)
    s = hist.score(val)
    results["baselines"]["historical_rate_bin_x_dow"] = evaluate(yva, s, best_f1_threshold(yva, s))
    results["baselines"]["persistence_prev30"] = evaluate(yva, val.gap_prev30.to_numpy(), 0.5)
    gip = gap_in_progress(val)
    results["baselines"]["gap_in_progress_rule"] = evaluate(yva, gip, 0.5)
    sl = since_last_score(val)
    results["baselines"]["since_last_train_threshold"] = evaluate(yva, sl, best_f1_threshold(yva, sl))
    joblib.dump(hist, MODELS / "historical_rate.joblib")
    val_scores = {"historical_rate_bin_x_dow": s, "since_last_train_threshold": sl}

    # ---- models ----
    for cfg in model_grid():
        name = cfg_name(cfg)
        t0 = time.time()
        model = build_model(cfg).fit(train[FEATURE_SETS[cfg["features"]]], ytr)
        score = model.predict_proba(val[FEATURE_SETS[cfg["features"]]])[:, 1]
        val_scores[name] = score
        thr = best_f1_threshold(yva, score)
        results["models"][name] = {"config": cfg, "fit_seconds": round(time.time() - t0, 1), **evaluate(yva, score, thr)}
        joblib.dump(model, MODELS / f"{name}.joblib")
        print(f"{name:45s} PR-AUC {results['models'][name]['pr_auc']:.4f}  F1 {results['models'][name]['f1']:.4f}  "
              f"({results['models'][name]['fit_seconds']}s)")

    # ---- selection on validation PR-AUC, per family x feature set, then overall ----
    def best(filter_fn):
        cands = {k: v for k, v in results["models"].items() if filter_fn(v["config"])}
        return max(cands, key=lambda k: cands[k]["pr_auc"])

    sel = {f"{fam}_{fs}": best(lambda c, fam=fam, fs=fs: c["family"] == fam and c["features"] == fs)
           for fam in ("logreg", "hgb") for fs in FEATURE_SETS}
    sel["overall"] = best(lambda c: True)
    results["selected"] = sel
    frozen = {k: {"model_file": f"{v}.joblib", "features": FEATURE_SETS[results['models'][v]['config']['features']],
                  "threshold": results["models"][v]["threshold"]} for k, v in sel.items()}
    frozen["historical_rate"] = {"model_file": "historical_rate.joblib",
                                 "threshold": results["baselines"]["historical_rate_bin_x_dow"]["threshold"]}
    frozen["since_last_train_threshold"] = {"threshold": results["baselines"]["since_last_train_threshold"]["threshold"]}
    # Same metrics restricted to bins where the gap is NOT already in progress at the bin start.
    sub = gip == 0
    results["subset_gap_not_in_progress"] = {"n": int(sub.sum()), "base_rate": round(float(yva[sub].mean()), 4)}
    for key, thr in [("historical_rate_bin_x_dow", frozen["historical_rate"]["threshold"]),
                     ("since_last_train_threshold", frozen["since_last_train_threshold"]["threshold"])] + \
                    [(sel[k], frozen[k]["threshold"]) for k in ("hgb_full", "logreg_full", "hgb_nolag")]:
        results["subset_gap_not_in_progress"][key] = evaluate(yva[sub], val_scores[key][sub], thr)
    (MODELS / "frozen.json").write_text(json.dumps(frozen, indent=2))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"val_metrics_{args.tag}.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps({"selected": sel, "baselines": results["baselines"]}, indent=2))


if __name__ == "__main__":
    np.random.seed(SEED)
    main()

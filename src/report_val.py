"""Validation-set diagnostics for a training run: PR curves and per-station metrics (no test data).

Writes results/figures/val_pr_curves_<tag>.png and results/val_by_station_<tag>.json.

Usage:
    python -m src.report_val --tag main
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from src.lamp_io import RED_STATIONS  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.models import HistoricalRate, since_last_score  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
PROC, MODELS, RESULTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "results"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = {"hgb_full": "#2a78d6", "logreg_full": "#eb6834", "hgb_nolag": "#1baf7a"}
LABELS = {"hgb_full": "Gradient boosting (with lags)", "logreg_full": "Logistic regression (with lags)",
          "hgb_nolag": "Gradient boosting (no lags)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    mdir = MODELS / a.tag
    frozen = json.loads((mdir / "frozen.json").read_text())
    val = pd.read_parquet(PROC / "dataset.parquet", filters=[("split", "==", "val")])
    y = val.label.to_numpy()
    scores = {k: joblib.load(mdir / frozen[k]["model_file"]).predict_proba(val[frozen[k]["features"]])[:, 1]
              for k in SERIES}
    hist = joblib.load(mdir / frozen["historical_rate"]["model_file"]).score(val)

    fig, ax = plt.subplots(figsize=(7, 5), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for k, s in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=SERIES[k], lw=2, label=LABELS[k])
    p, r, _ = precision_recall_curve(y, hist)
    ax.plot(r, p, color=MUTED, lw=2, ls="--", label="Historical rate (non-AI)")
    p, r, _ = precision_recall_curve(y, since_last_score(val))
    ax.plot(r, p, color=INK2, lw=2, ls=":", label="Minutes since last train (non-AI rule)")
    pers = evaluate(y, val.gap_prev30.to_numpy(), 0.5)
    ax.plot(pers["recall"], pers["precision"], "o", ms=8, color=INK2, mec=SURFACE, mew=2,
            label="Persistence (non-AI)")
    ax.axhline(y.mean(), color=AXIS, lw=1)
    ax.text(0.5, y.mean() - 0.015, f"base rate {y.mean():.1%}", ha="center", va="top", color=MUTED, fontsize=8)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("Recall", color=INK2), ax.set_ylabel("Precision", color=INK2)
    ax.set_title(f"Validation precision-recall (Jun-Nov 2025), run '{a.tag}'", color=INK, fontsize=11, loc="left")
    ax.grid(color=GRID, lw=0.6)
    for s in ax.spines.values():
        s.set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"val_pr_curves_{a.tag}.png", facecolor=SURFACE)

    best = frozen["overall"]
    s = joblib.load(mdir / best["model_file"]).predict_proba(val[best["features"]])[:, 1]
    by = {}
    for st, g in val.assign(score=s).groupby("parent_station"):
        by[RED_STATIONS[st]] = evaluate(g.label.to_numpy(), g.score.to_numpy(), best["threshold"])
    (RESULTS / f"val_by_station_{a.tag}.json").write_text(json.dumps({"model": best["model_file"], "by_station": by}, indent=2))
    print(f"wrote figure and per-station metrics for run '{a.tag}' (best model {best['model_file']})")


if __name__ == "__main__":
    main()

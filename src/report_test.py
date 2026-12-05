"""Figures for the test period, drawn from the stored one-time test predictions and results/test_slices_<tag>.json.

Writes to results/figures/:
  test_pr_curves_<tag>.png        precision-recall curves, all methods
  test_by_station_<tag>.png       base rate and model PR-AUC per station and direction, in line order
  test_failure_slices_<tag>.png   model recall and precision by gap phase, day type, time band, snowfall
  kendall_time_bands_<tag>.png    Kendall/MIT base rate and PR-AUC by time band and direction
  kendall_day_example_<tag>.png   one Kendall/MIT day: each train's headway and the per-bin outcome
and results/kendall_day_example_<tag>.json (counts shown in that figure).
Run `python -m src.analyze_test` first.

Usage:
    python -m src.report_test --tag main
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from src.analyze_test import DIRECTION, KENDALL, TIME_BANDS, missing_headway_days  # noqa: E402
from src.dataset import BIN_SEC, EXCESS_S, RATIO_K  # noqa: E402
from src.lamp_io import RED_STATIONS  # noqa: E402
from src.metrics import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC, MODELS, RESULTS = ROOT / "data" / "processed", ROOT / "models", ROOT / "results"
FIG = RESULTS / "figures"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DIR_COLOR = {"northbound (to Alewife)": BLUE, "southbound (to Ashmont/Braintree)": ORANGE}
DIR_SHORT = {"northbound (to Alewife)": "Northbound (to Alewife)",
             "southbound (to Ashmont/Braintree)": "Southbound (to Ashmont/Braintree)"}
TRUNK = list(RED_STATIONS.values())[:13]
ASHMONT, BRAINTREE = list(RED_STATIONS.values())[13:17], list(RED_STATIONS.values())[17:]


def style(ax, title: str | None = None) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(AXIS)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")


def new_fig(*args, **kw):
    fig, axes = plt.subplots(*args, dpi=200, **kw)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, facecolor=SURFACE)
    plt.close(fig)


def pr_curves(p: pd.DataFrame, tag: str) -> None:
    y = p.label.to_numpy()
    fig, ax = new_fig(figsize=(7, 5))
    for col, color, lab in [("score_hgb_full", BLUE, "Gradient boosting (with lags, selected)"),
                            ("score_logreg_full", ORANGE, "Logistic regression (with lags)"),
                            ("score_hgb_nolag", AQUA, "Gradient boosting (no lags)")]:
        pr, rc, _ = precision_recall_curve(y, p[col])
        ax.plot(rc, pr, color=color, lw=2, label=lab)
    pr, rc, _ = precision_recall_curve(y, p.score_historical)
    ax.plot(rc, pr, color=MUTED, lw=2, ls="--", label="Historical rate (non-AI)")
    pr, rc, _ = precision_recall_curve(y, p.score_since_last)
    ax.plot(rc, pr, color=INK2, lw=2, ls=":", label="Minutes since last train (non-AI rule)")
    pers = evaluate(y, p.score_persistence.to_numpy(), 0.5)
    ax.plot(pers["recall"], pers["precision"], "o", ms=8, color=INK2, mec=SURFACE, mew=2, label="Persistence (non-AI)")
    ax.axhline(y.mean(), color=AXIS, lw=1)
    ax.text(0.5, y.mean() - 0.015, f"base rate {y.mean():.1%}", ha="center", va="top", color=MUTED, fontsize=8)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("Recall", color=INK2), ax.set_ylabel("Precision", color=INK2)
    style(ax, f"Test precision-recall (Dec 2025-Nov 2026, {len(y):,} station-direction-bins)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    save(fig, f"test_pr_curves_{tag}.png")


def by_station(sl: dict, tag: str) -> None:
    sd = sl["by_station_direction"]
    order = TRUNK + ASHMONT + BRAINTREE
    x = {s: i for i, s in enumerate(order)}
    fig, axes = new_fig(2, 1, figsize=(9, 6), sharex=True)
    for ax, key, ylab in [(axes[0], "base_rate", "Share of bins with a gap"), (axes[1], "pr_auc", "Model PR-AUC")]:
        for d, color in DIR_COLOR.items():
            for seg in (TRUNK, ASHMONT, BRAINTREE):
                pts = [(x[s], sd[f"{s} | {d}"]["base_rate"] if key == "base_rate" else sd[f"{s} | {d}"]["model"]["pr_auc"])
                       for s in seg if f"{s} | {d}" in sd]
                if pts:
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, "-o", color=color, lw=2, ms=4, mec=SURFACE, mew=1,
                            label=DIR_SHORT[d] if seg is TRUNK else None)
        ax.axvspan(x["Kendall/MIT"] - 0.4, x["Kendall/MIT"] + 0.4, color=GRID, alpha=0.6, lw=0, zorder=0)
        for b in (len(TRUNK) - 0.5, len(TRUNK) + len(ASHMONT) - 0.5):
            ax.axvline(b, color=AXIS, lw=1)
        ax.set_ylim(0, 0.8 if key == "pr_auc" else 0.45)
        ax.set_ylabel(ylab, color=INK2, fontsize=9)
        style(ax)
    ps = sd["Park Street | southbound (to Ashmont/Braintree)"]
    axes[0].annotate("LAMP headway missing\nfrom 13 Aug 2026 (D18)", xy=(x["Park Street"], ps["base_rate"]),
                     xytext=(x["Park Street"] - 0.5, 0.06), fontsize=7, color=MUTED, ha="center",
                     arrowprops={"arrowstyle": "-", "color": AXIS, "lw": 0.8})
    axes[0].text(x["Kendall/MIT"], 0.43, "Kendall/MIT", ha="center", va="top", fontsize=7, color=INK2)
    for lab, lo, n in [("Trunk", 0, len(TRUNK)), ("Ashmont branch", len(TRUNK), len(ASHMONT)),
                       ("Braintree branch", len(TRUNK) + len(ASHMONT), len(BRAINTREE))]:
        axes[1].text(lo + (n - 1) / 2, 0.03, lab, ha="center", fontsize=7, color=MUTED)
    axes[0].set_title("Test period by station and direction (stations in line order, Alewife first)",
                      color=INK, fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")
    axes[1].set_xticks(range(len(order)), order, rotation=60, ha="right", fontsize=7)
    save(fig, f"test_by_station_{tag}.png")


def failure_slices(sl: dict, tag: str) -> None:
    fa = sl["failure_analysis"]
    days = fa["days_per_snow_class"]
    rows = [("Gap phase", None),
            ("Continuation (gap in previous bin)", fa["by_phase"]["continuation"]),
            ("Onset, line-wide gaps >10% just before", fa["onset_by_line_gap_share_prev30"][">0.1"]),
            ("Onset, line-wide gaps 0-10% just before", fa["onset_by_line_gap_share_prev30"]["(0, 0.1]"]),
            ("Onset, no line-wide gap just before", fa["onset_by_line_gap_share_prev30"]["0"]),
            ("Day type", None)] + \
           [(k.capitalize(), fa["by_day_type"][k]) for k in ("weekday", "weekend", "holiday")] + \
           [("Time of day", None)] + [(n, fa["by_time_band"][n]) for n, _, _ in TIME_BANDS] + \
           [("Daily snowfall", None)] + \
           [(f"{k} ({days[k]} days)", fa["by_daily_snowfall"][k])
            for k in ("no snow", "<2.5 cm", "2.5-10.0 cm", ">=10.0 cm")]
    fig, axes = new_fig(1, 2, figsize=(9, 7.5), sharey=True)
    ypos = np.arange(len(rows))[::-1]
    for ax, metric, title in [(axes[0], "recall", "Recall: share of gaps the model flagged"),
                              (axes[1], "precision", "Precision: share of flags that were gaps")]:
        for yv, (lab, m) in zip(ypos, rows):
            if m is None:
                continue
            v = m["model"][metric]
            ax.barh(yv, v, height=0.6, color=BLUE)
            ax.text(v + 0.01, yv, f"{v:.2f}", va="center", fontsize=7, color=INK2,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.5})
        overall = sl["overall"]["model"][metric]
        ax.axvline(overall, color=INK2, lw=1, ls="--")
        ax.text(overall, -0.9, f"all test {overall:.2f}", fontsize=7, color=INK2, ha="center", va="center",
                bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.5})
        ax.set_ylim(-1.4, len(rows) - 0.4)
        ax.set_xlim(0, 1.05)
        style(ax, title)
        ax.grid(axis="y", visible=False)
    labels = [lab if m is not None else lab.upper() for lab, m in rows]
    axes[0].set_yticks(ypos, labels, fontsize=7)
    for t, (_, m) in zip(axes[0].get_yticklabels(), rows):
        t.set_color(INK if m is None else INK2)
        if m is None:
            t.set_fontweight("bold")
    fig.suptitle("Where the selected model misses: test period, all stations (threshold frozen on validation)",
                 color=INK, fontsize=10, x=0.01, ha="left")
    save(fig, f"test_failure_slices_{tag}.png")


def kendall_bands(sl: dict, tag: str) -> None:
    kd = sl["kendall_mit"]["by_direction_x_time_band"]
    bands = [n for n, _, _ in TIME_BANDS]
    xs = np.arange(len(bands))
    fig, axes = new_fig(1, 2, figsize=(10, 4.2))
    for d, color in DIR_COLOR.items():
        axes[0].plot(xs, [kd[d][b]["base_rate"] for b in bands], "-o", color=color, lw=2, ms=5, mec=SURFACE,
                     label=DIR_SHORT[d])
        axes[1].plot(xs, [kd[d][b]["model"]["pr_auc"] for b in bands], "-o", color=color, lw=2, ms=5, mec=SURFACE,
                     label=f"{DIR_SHORT[d].split(' ')[0]}: model")
        axes[1].plot(xs, [kd[d][b]["since_last_rule"]["pr_auc"] for b in bands], ":", color=color, lw=2,
                     label=f"{DIR_SHORT[d].split(' ')[0]}: since-last-train rule")
    for ax, ylab, top in [(axes[0], "Share of bins with a gap", 0.45), (axes[1], "PR-AUC", 0.85)]:
        ax.set_xticks(xs, ["Early\n05-07", "AM peak\n07-09:30", "Midday\n09:30-16", "PM peak\n16-18:30",
                           "Evening\n18:30-21", "Late\n21-close"], fontsize=7)
        ax.set_ylim(0, top)
        ax.set_ylabel(ylab, color=INK2, fontsize=9)
        style(ax)
    axes[0].set_title("Kendall/MIT: how often a gap occurs", color=INK, fontsize=10, loc="left")
    axes[1].set_title("Kendall/MIT: ranking quality, model vs rule", color=INK, fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower center")
    axes[1].legend(frameon=False, fontsize=7, labelcolor=INK2, loc="lower center", ncol=2)
    save(fig, f"kendall_time_bands_{tag}.png")


def pick_example_day(p: pd.DataFrame, flagged_dates: set) -> int:
    """D17 rule: the non-holiday weekday whose Kendall/MIT positive-bin count is closest to the weekday median."""
    k = p[(p.parent_station == KENDALL) & (p.dow < 5) & (p.is_holiday == 0) & ~p.service_date.isin(flagged_dates)]
    cnt = k.groupby("service_date").label.sum()
    dist = (cnt - cnt.median()).abs()
    return int(dist[dist == dist.min()].index.min())


def kendall_day(p: pd.DataFrame, thr: float, tag: str, flagged_dates: set) -> dict:
    day = pick_example_day(p, flagged_dates)
    dep = pd.read_parquet(PROC / "red_departures.parquet", filters=[("service_date", "==", day),
                                                                     ("parent_station", "==", KENDALL)])
    pb = pd.read_parquet(PROC / "planned_bins.parquet", filters=[("service_date", "==", day),
                                                                ("parent_station", "==", KENDALL)])
    k = p[(p.service_date == day) & (p.parent_station == KENDALL)].copy()
    k["pred"] = k.score_overall >= thr
    out_col = {"caught (true positive)": BLUE, "missed (false negative)": ORANGE, "false alarm (false positive)": MUTED}
    fig, axes = new_fig(2, 1, figsize=(10, 5.5), sharex=True)
    info = {"service_date": day}
    for ax, (did, d) in zip(axes, [(True, "northbound (to Alewife)"), (False, "southbound (to Ashmont/Braintree)")]):
        g = k[k.direction_id == did]
        for _, r in g.iterrows():
            kind = ("caught (true positive)" if r.label and r.pred else "missed (false negative)" if r.label
                    else "false alarm (false positive)" if r.pred else None)
            if kind:
                ax.axvspan(r.bin * 0.5, r.bin * 0.5 + 0.5, color=out_col[kind], alpha=0.25, lw=0)
        b = pb[pb.direction_id == did].sort_values("bin")
        thr_min = np.maximum(RATIO_K * b.planned_hw_s, b.planned_hw_s + EXCESS_S) / 60
        ax.step(np.r_[b.bin * 0.5, b.bin.iloc[-1] * 0.5 + 0.5], np.r_[thr_min, thr_min.iloc[-1]], where="post",
                color=INK2, lw=1, ls="--")
        dd = dep[(dep.direction_id == did) & dep.headway_s.notna()]
        ax.plot(dd.dep_sec / 3600, dd.headway_s / 60, "o", ms=3, color=INK, mew=0)
        ax.set_ylabel("Minutes since\nprevious train", color=INK2, fontsize=8)
        ax.set_ylim(0, max(30, float(dd.headway_s.max() / 60) + 2) if len(dd) else 30)
        style(ax, DIR_SHORT[d])
        info[d] = {"bins": int(len(g)), "gap_bins": int(g.label.sum()),
                   "caught": int((g.label & g.pred).sum()), "missed": int((g.label & ~g.pred).sum()),
                   "false_alarms": int((~g.label.astype(bool) & g.pred).sum())}
    ticks = np.arange(5, 26, 2)
    axes[1].set_xticks(ticks, [f"{t % 24:02d}:00" for t in ticks])
    axes[1].set_xlim(5, 25.5)
    handles = [Patch(color=c, alpha=0.4, label=lab) for lab, c in out_col.items()] + \
              [plt.Line2D([], [], color=INK2, ls="--", label="gap threshold (2x planned and +5 min)"),
               plt.Line2D([], [], color=INK, marker="o", ls="", ms=3, label="a train departing Kendall/MIT")]
    fig.legend(handles=handles, frameon=False, fontsize=7, labelcolor=INK2, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.0))
    date = pd.Timestamp(str(day))
    fig.suptitle(f"Kendall/MIT on {date:%a %d %b %Y} (a typical weekday by the D17 rule): "
                 "each 30-min window coloured by the model's outcome", color=INK, fontsize=10, x=0.01, ha="left")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(FIG / f"kendall_day_example_{tag}.png", facecolor=SURFACE)
    plt.close(fig)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    sl = json.loads((RESULTS / f"test_slices_{a.tag}.json").read_text())
    p = pd.read_parquet(PROC / f"test_predictions_{a.tag}.parquet")
    feats = pd.read_parquet(PROC / "dataset.parquet", filters=[("split", "==", "test")],
                            columns=["service_date", "parent_station", "direction_id", "bin", "dow", "is_holiday"])
    p = p.merge(feats, on=["service_date", "parent_station", "direction_id", "bin"], validate="one_to_one")
    thr = sl["thresholds"]["model"]
    flagged_dates = set(missing_headway_days(pd.read_parquet(PROC / "red_departures.parquet")).service_date)
    pr_curves(p, a.tag)
    by_station(sl, a.tag)
    failure_slices(sl, a.tag)
    kendall_bands(sl, a.tag)
    info = kendall_day(p, thr, a.tag, flagged_dates)
    (RESULTS / f"kendall_day_example_{a.tag}.json").write_text(json.dumps(info, indent=2))
    print(f"wrote 5 figures to results/figures/; example day {info['service_date']}")


if __name__ == "__main__":
    main()

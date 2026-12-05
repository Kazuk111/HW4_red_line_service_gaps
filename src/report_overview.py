"""Month-by-month overview of the labelled data: gap rate and planned weekday service, with the time split.

Descriptive only (no model). Supports the webpage's explanation of the chronological split and of the schedule
change inside the training period (DECISIONS.md D13).

Writes results/monthly_overview.json and results/figures/monthly_overview.png.

Usage:
    python -m src.report_overview
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.dataset import SPLITS
from src.report_test import BLUE, INK2, MUTED, PROC, RESULTS, new_fig, save, style


def monthly_table() -> pd.DataFrame:
    """Per calendar month: split, labelled bins, gap rate, mean planned departures per non-holiday weekday."""
    d = pd.read_parquet(PROC / "dataset.parquet", columns=["service_date", "split", "label", "is_holiday"])
    if d.empty:
        raise ValueError("dataset.parquet is empty; run `python -m src.dataset` first")
    d["month"] = (d.service_date // 100).astype(int)
    m = d.groupby("month").agg(split=("split", "first"), n_splits=("split", "nunique"), bins=("label", "size"),
                               positives=("label", "sum"), gap_rate=("label", "mean")).reset_index()
    if (m.n_splits > 1).any():
        raise ValueError("a calendar month spans two splits; the split boundaries are expected at month starts")
    holidays = set(d.loc[d.is_holiday == 1, "service_date"].unique())
    p = pd.read_parquet(PROC / "planned_departures.parquet", columns=["service_date"])
    per_day = p.groupby("service_date").size().rename("planned").reset_index()
    dates = pd.to_datetime(per_day.service_date.astype(str), format="%Y%m%d")
    weekday = (dates.dt.dayofweek < 5) & ~per_day.service_date.isin(holidays)
    per_day = per_day[weekday]
    per_day["month"] = (per_day.service_date // 100).astype(int)
    planned = per_day.groupby("month").planned.mean().rename("weekday_planned_departures")
    m = m.merge(planned, on="month", how="left").drop(columns="n_splits")
    m["weekday_planned_departures"] = m.weekday_planned_departures.round(0).astype("Int64")
    return m


def figure(m: pd.DataFrame) -> None:
    x = np.arange(len(m))
    labels = [f"{str(v)[:4]}-{str(v)[4:]}" for v in m.month]
    fig, axes = new_fig(2, 1, figsize=(8, 5.2), sharex=True)
    panels = [(axes[0], m.gap_rate * 100, "Share of 30-minute windows with a service gap (%)"),
              (axes[1], m.weekday_planned_departures.astype(float),
               "Planned Red Line departures per weekday (all stations and directions)")]
    for ax, y, title in panels:
        style(ax, title)
        for name, shade in (("val", "#f3f2ec"), ("test", "#e8e6dd")):
            idx = np.flatnonzero(m.split == name)
            ax.axvspan(idx.min() - 0.5, idx.max() + 0.5, color=shade, zorder=0)
            ax.axvline(idx.min() - 0.5, color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=4, zorder=3)
        ax.set_ylim(0, None)
    top = axes[0].get_ylim()[1]
    for name, text in (("train", "train"), ("val", "validation"), ("test", "test (scored once)")):
        idx = np.flatnonzero(m.split == name)
        axes[0].text((idx.min() + idx.max()) / 2, top * 0.97, text, ha="center", va="top", fontsize=8, color=INK2)
    axes[1].set_xticks(x[::2], labels[::2], rotation=45, ha="right")
    axes[1].tick_params(axis="x", colors=MUTED)
    save(fig, "monthly_overview.png")


def main() -> None:
    m = monthly_table()
    figure(m)
    # gap rates are kept unrounded (positives / bins) so the webpage can round them once
    by_split = {s: {"months": int((m.split == s).sum()),
                    "gap_rate_min": float(m.loc[m.split == s, "gap_rate"].min()),
                    "gap_rate_max": float(m.loc[m.split == s, "gap_rate"].max())} for s in SPLITS}
    first, last_train = m.iloc[0], m[m.split == "train"].iloc[-1]
    out = {"months": json.loads(m.to_json(orient="records")),
           "by_split": by_split,
           "weekday_planned_departures": {"first_month": int(first.month),
                                          "first_month_value": int(first.weekday_planned_departures),
                                          "max_value": int(m.weekday_planned_departures.max()),
                                          "max_month": int(m.loc[m.weekday_planned_departures.idxmax(), "month"]),
                                          "last_train_month": int(last_train.month),
                                          "last_train_month_value": int(last_train.weekday_planned_departures)}}
    (RESULTS / "monthly_overview.json").write_text(json.dumps(out, indent=2))
    print("wrote results/monthly_overview.json and results/figures/monthly_overview.png")


if __name__ == "__main__":
    main()

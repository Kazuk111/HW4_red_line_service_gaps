"""Build the GitHub Pages site (docs/) from the result files.

Every number on the page is read from results/*.json, results/test_days_<tag>.csv or models/<tag>/frozen.json, or
from the constants that define the label and the slices in src/. The page text is a template with {{placeholders}};
tests/test_site.py checks that the template itself contains no hand-typed numbers. Qualitative sentences that depend
on the results ("weekend recall is lower", ...) are guarded by `claim(...)` and the build fails if one stops being
true.

Usage:
    python -m src.build_site --tag main
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
from pathlib import Path

import pandas as pd

from src.analyze_alerts import LEAD_S
from src.analyze_test import COLD_C, DIRECTION, HEAVY_SNOW_DAY_CM, KENDALL, TIME_BANDS
from src.dataset import BIN_SEC, EXCESS_S, RATIO_K, SPLITS
from src.download_alerts import URL as ALERTS_URL
from src.download_gtfs import BASE_URL as GTFS_URL
from src.download_lamp import INDEX_URL as LAMP_INDEX_URL
from src.lamp_io import RED_STATIONS

ROOT = Path(__file__).resolve().parents[1]
RESULTS, MODELS, DOCS = ROOT / "results", ROOT / "models", ROOT / "docs"
SITE_TEMPLATE = Path(__file__).with_name("site_template.html")
SITE_CSS = Path(__file__).with_name("site.css")

# Set before publishing; the page omits what is not set.
REPO_URL: str | None = "https://github.com/Kazuk111/HW4_red_line_service_gaps"
AUTHOR: str | None = None
# The license document that https://www.mbta.com/developers links to (checked 2026-12-04).
LICENSE_URL = "https://www.mass.gov/files/documents/2017/10/27/develop_license_agree_0.pdf"

NB, SB = DIRECTION[True], DIRECTION[False]
TRUNK = list(RED_STATIONS.values())[:13]
BRANCHES = list(RED_STATIONS.values())[13:]
FIGURES = ["monthly_overview.png", "test_pr_curves_{tag}.png", "kendall_time_bands_{tag}.png",
           "kendall_day_example_{tag}.png", "test_by_station_{tag}.png", "test_failure_slices_{tag}.png"]


class ClaimError(AssertionError):
    """A sentence on the page is no longer supported by the results."""


def claim(cond: bool, text: str) -> None:
    if not cond:
        raise ClaimError(f"page claim no longer holds: {text}")


# ---------- formatting ----------
# Result files store metrics rounded to 4 decimals (some values to 2). The page shows them with the same number of
# decimals (metrics 0.xxxx, shares xx.xx%), so every number can be found as-is in results/. Rounding a stored value
# again could be off by one in the last digit when it ends in exactly 5 (0.5575 may come from 0.55749 or 0.55751):
# fmt() refuses that. Metrics that can be recomputed from confusion counts go through mx() and are checked against
# the stored value.
class AmbiguousRounding(ValueError):
    """A stored, already-rounded value cannot be rounded again without possibly changing the last digit."""


def fmt(x: float, nd: int, stored_dp: int | None = 4) -> str:
    if stored_dp is not None and stored_dp > nd:
        tail = f"{x:.{stored_dp}f}"[-(stored_dp - nd):]
        if tail == "5" + "0" * (stored_dp - nd - 1):
            raise AmbiguousRounding(f"{x} (stored to {stored_dp} dp) cannot be shown with {nd} dp")
    return f"{x:.{nd}f}"


def d4(x: float, stored_dp: int | None = 4) -> str:
    return fmt(x, 4, stored_dp)


def pct(x: float, nd: int = 2, stored_dp: int | None = 4) -> str:
    fmt(x, nd + 2, stored_dp)  # ambiguity check on the fraction
    return f"{100 * x:.{nd}f}%"


def mx(d: dict, key: str) -> tuple[float, bool]:
    """Metric `key` of metrics dict `d`, recomputed exactly from counts when the counts are there."""
    tp, fp, fn, tn = (d.get(k) for k in ("tp", "fp", "fn", "tn"))
    exact = None
    if key == "precision" and None not in (tp, fp):
        exact = tp / (tp + fp) if tp + fp else 0.0
    elif key == "recall" and None not in (tp, fn):
        exact = tp / (tp + fn) if tp + fn else 0.0
    elif key == "f1" and None not in (tp, fp, fn):
        exact = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    elif key == "accuracy" and None not in (tp, fp, fn, tn):
        exact = (tp + tn) / (tp + fp + fn + tn)
    elif key == "recall" and "caught" in d and "gap_bins" in d:
        exact = d["caught"] / d["gap_bins"] if d["gap_bins"] else 0.0
    elif key == "recall" and tp is not None and "positives" in d:
        exact = tp / d["positives"] if d["positives"] else 0.0
    elif key == "precision" and tp is not None and "predicted" in d:
        exact = tp / d["predicted"] if d["predicted"] else 0.0
    elif key == "base_rate" and "positives" in d and "n" in d:
        exact = d["positives"] / d["n"]
    elif key == "base_rate" and None not in (tp, fp, fn, tn):
        exact = (tp + fn) / (tp + fp + fn + tn)
    if exact is None:
        return d[key], False
    if abs(exact - d[key]) > 0.00005 + 1e-12:
        raise ValueError(f"stored {key}={d[key]} disagrees with counts ({exact})")
    return exact, True


def m4(d: dict, key: str) -> str:
    x, exact = mx(d, key)
    return d4(x, None if exact else 4)


def mpct(d: dict, key: str = "base_rate", nd: int = 2) -> str:
    x, exact = mx(d, key)
    return pct(x, nd, None if exact else 4)


def num(x: float) -> str:
    return f"{int(round(x)):,}"


def day(yyyymmdd: int, weekday: bool = False) -> str:
    t = pd.Timestamp(str(yyyymmdd))
    s = f"{t.day} {t:%b %Y}"
    return f"{t:%a} {s}" if weekday else s


def month(yyyymm: int) -> str:
    return f"{pd.Timestamp(str(yyyymm) + '01'):%b %Y}"


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


# ---------- inputs ----------
def load_inputs(tag: str) -> dict:
    files = {"ds": RESULTS / "dataset_summary.json", "val": RESULTS / f"val_metrics_{tag}.json",
             "recent": RESULTS / "val_metrics_recent.json", "test": RESULTS / f"test_metrics_{tag}.json",
             "slices": RESULTS / f"test_slices_{tag}.json", "alerts": RESULTS / f"test_alerts_{tag}.json",
             "leak": RESULTS / "leak_checks.json", "month": RESULTS / "monthly_overview.json",
             "kday": RESULTS / f"kendall_day_example_{tag}.json", "frozen": MODELS / tag / "frozen.json",
             "eda": RESULTS / "eda" / "label_candidates_2025-02-01_2025-02-28.json"}
    missing = [str(p.relative_to(ROOT)) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"result files missing (run the pipeline in README first): {missing}")
    r = {k: json.loads(p.read_text()) for k, p in files.items()}
    r["days"] = pd.read_csv(RESULTS / f"test_days_{tag}.csv")
    return r


# ---------- tables ----------
TEST_ROWS = [  # (section, key in test_metrics, key in val selected/baselines, label, kind)
    ("models", "overall", "overall", "Gradient boosting, with recent operations (selected)", "AI model"),
    ("models", "logreg_full", "logreg_full", "Logistic regression, with recent operations", "AI model"),
    ("models", "hgb_nolag", "hgb_nolag", "Gradient boosting, calendar + schedule + weather only", "AI model"),
    ("models", "logreg_nolag", "logreg_nolag", "Logistic regression, calendar + schedule + weather only", "AI model"),
    ("baselines", "since_last_train_threshold", "since_last_train_threshold",
     "Rule: minutes since the last train ÷ planned headway", "non-AI baseline"),
    ("baselines", "gap_in_progress_rule", "gap_in_progress_rule", "Rule: a gap is already in progress",
     "non-AI baseline"),
    ("baselines", "persistence_prev30", "persistence_prev30", "Persistence: a gap in the previous half hour",
     "non-AI baseline"),
    ("baselines", "historical_rate_bin_x_dow", "historical_rate_bin_x_dow",
     "Historical gap rate by time of day × day of week", "non-AI baseline"),
    ("baselines", "always_no_delay", "always_no_delay", "Always “no gap”", "non-AI baseline"),
]


def table(head: list[str], rows: list[list[str]], caption: str, first_col_text: bool = True,
          cls: str = "") -> str:
    th = "".join(f"<th scope=\"col\">{esc(h)}</th>" for h in head)
    body = []
    for r in rows:
        if isinstance(r, str):  # group heading row
            body.append(f"<tr class=\"group\"><th colspan=\"{len(head)}\" scope=\"rowgroup\">{esc(r)}</th></tr>")
            continue
        cells = [f"<th scope=\"row\">{r[0]}</th>" if first_col_text else f"<td>{r[0]}</td>"]
        cells += [f"<td>{c}</td>" for c in r[1:]]
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f"<div class=\"table-wrap\"><table class=\"{cls}\"><caption>{esc(caption)}</caption>"
            f"<thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table></div>")


def val_entry(val: dict, key: str) -> dict:
    return val["models"][val["selected"][key]] if key in val["selected"] else val["baselines"][key]


def test_table(r: dict) -> str:
    rows, group = [], None
    for sec, tkey, vkey, label, kind in TEST_ROWS:
        if kind != group:
            rows.append("AI models" if kind == "AI model" else "Non-AI baselines")
            group = kind
        t, v = r["test"][sec][tkey], val_entry(r["val"], vkey)
        name = f"<strong>{esc(label)}</strong>" if tkey == "overall" else esc(label)
        rows.append([name, d4(v["pr_auc"]), d4(t["pr_auc"]), m4(t, "f1"), m4(t, "precision"), m4(t, "recall"),
                     m4(t, "accuracy"), d4(t["roc_auc"])])
    return table(["Method", "PR-AUC (validation)", "PR-AUC (test)", "F1", "Precision", "Recall", "Accuracy",
                  "ROC-AUC (reference)"], rows,
                 "Test year, all windows. F1, precision, recall and accuracy use the threshold chosen on validation.",
                 cls="num")


def confusion_table(r: dict) -> str:
    m = r["test"]["models"]["overall"]
    rows = [["Gap happened", num(m["tp"]) + " <span class=\"note\">caught</span>",
             num(m["fn"]) + " <span class=\"note\">missed</span>"],
            ["No gap", num(m["fp"]) + " <span class=\"note\">false alarm</span>",
             num(m["tn"]) + " <span class=\"note\">correctly quiet</span>"]]
    return table(["", "Model warned", "Model did not warn"], rows,
                 "Selected model on the test year: windows by outcome.", cls="num confusion")


def subset_table(r: dict) -> str:
    s = r["test"]["subset_gap_not_in_progress"]
    items = [("overall", "Gradient boosting, with recent operations (selected)"),
             ("logreg_full", "Logistic regression, with recent operations"),
             ("since_last_train_threshold", "Rule: minutes since the last train ÷ planned headway"),
             ("historical_rate_bin_x_dow", "Historical gap rate by time of day × day of week")]
    rows = [[esc(lab), d4(s[k]["pr_auc"]), m4(s[k], "f1"), m4(s[k], "precision"), m4(s[k], "recall")]
            for k, lab in items]
    return table(["Method", "PR-AUC", "F1", "Precision", "Recall"], rows,
                 f"Test windows with no gap in progress at the start ({num(s['n'])} windows, "
                 f"gap rate {mpct(s['overall'])}).", cls="num")


def metrics_row(label: str, x: dict, rule: bool = True) -> list[str]:
    row = [label, num(x["n"]), mpct(x), d4(x["model"]["pr_auc"]), m4(x["model"], "f1"),
           m4(x["model"], "precision"), m4(x["model"], "recall")]
    if rule:
        row += [d4(x["since_last_rule"]["pr_auc"]), m4(x["since_last_rule"], "f1")]
    return row


METRIC_HEAD = ["", "Windows", "Gap rate", "Model PR-AUC", "Model F1", "Precision", "Recall", "Rule PR-AUC",
               "Rule F1"]


def kendall_table(r: dict) -> str:
    k = r["slices"]["kendall_mit"]
    rows = [metrics_row("Both directions", k["all"]),
            metrics_row("Northbound (to Alewife)", k["by_direction"][NB]),
            metrics_row("Southbound (to Ashmont/Braintree)", k["by_direction"][SB])]
    return table(METRIC_HEAD, rows, "Kendall/MIT, test year. “Rule” is the minutes-since-last-train baseline.",
                 cls="num")


def kendall_band_table(r: dict) -> str:
    k = r["slices"]["kendall_mit"]["by_direction_x_time_band"]
    rows = []
    for d, lab in ((NB, "Northbound"), (SB, "Southbound")):
        rows.append(lab)
        for band, _, _ in TIME_BANDS:
            rows.append(metrics_row(esc(band), k[d][band]))
    return table(METRIC_HEAD, rows, "Kendall/MIT by time of day (time of the service day).", cls="num")


def failure_table(r: dict) -> str:
    fa = r["slices"]["failure_analysis"]
    groups = [("Gap phase (previous window at the same station and direction)", "by_phase",
               [("onset", "Gap starts (no gap in the previous window)"),
                ("continuation", "Gap continues from the previous window"),
                ("no previous bin", "First window of the service day")]),
              ("Day type", "by_day_type", [("weekday", "Weekday"), ("weekend", "Weekend"), ("holiday", "Holiday")]),
              ("Time of day", "by_time_band", [(b, b) for b, _, _ in TIME_BANDS]),
              ("Daily snowfall", "by_daily_snowfall", [(k, k) for k in fa["by_daily_snowfall"]]),
              ("Temperature at the window start", "by_temperature",
               [(k, k) for k in fa["by_temperature"] if k != "weather missing"])]
    rows = []
    for title, key, items in groups:
        rows.append(title)
        for k, lab in items:
            rows.append(metrics_row(esc(lab), fa[key][k]))
    return table(METRIC_HEAD, rows, "All stations, test year, by slice.", cls="num")


def alert_tables(r: dict) -> tuple[str, str, str]:
    a = r["alerts"]
    v = a["variants"][next(iter(a["variants"]))]
    rows = []
    for key, title in (("all_bins", "All windows"), ("onset_bins", "Windows where a gap could start"),
                       ("sudden_onset_bins", "… and the whole line was calm in the previous half hour")):
        rows.append(title)
        for lab in ("during alert", "no alert"):
            x = v[key][lab]
            rows.append(metrics_row("During an alert" if lab == "during alert" else "No alert", x))
    split = table(METRIC_HEAD, rows, "Test windows with and without an unplanned MBTA disruption alert "
                                     "(matched after the fact).", cls="num")
    cause_rows = [[esc(g.capitalize()), num(x["n"]), num(x["positives"]), mpct(x),
                   m4(x["model"], "recall"), m4(x["model"], "precision")]
                  for g, x in sorted(a["primary_by_cause_group"].items(), key=lambda kv: -kv[1]["positives"])]
    cause = table(["Alert cause", "Windows", "Gap windows", "Gap rate", "Model recall", "Precision"], cause_rows,
                  "Windows during an alert, by the cause MBTA gave.", cls="num")
    ex_rows = []
    for e in a["examples"]["most_missed_onsets"]:
        ex_rows.append([esc(e["created"]), f"<span class=\"quote\">{esc(e['header'])}</span>",
                        f"{e['live_h']:.2f}", num(e["gap_bins"]), m4(e, "recall"), num(e["missed_onsets"])])
    examples = table(["Alert posted", "MBTA alert text (first version)", "Hours live", "Gap windows",
                      "Model recall", "Missed gap starts"], ex_rows,
                     "The five alerts with the most missed gap starts (rule fixed before matching).",
                     first_col_text=False, cls="num examples")
    return split, cause, examples


# ---------- values ----------
def station_rate(sd: dict, station: str, direction: str) -> float:
    return mx(sd[f"{station} | {direction}"], "base_rate")[0]  # exact (positives / n)


def rate_range(sd: dict, stations: list[str], direction: str) -> tuple[float, float]:
    vals = [mx(sd[f"{s} | {direction}"], "base_rate")[0] for s in stations if f"{s} | {direction}" in sd]
    return min(vals), max(vals)


def collect(r: dict, tag: str) -> dict[str, str]:
    v: dict[str, str] = {}
    ds, val, test, s, al, lk, mo = r["ds"], r["val"], r["test"], r["slices"], r["alerts"], r["leak"], r["month"]
    sel, best_rule = test["models"]["overall"], test["baselines"]["since_last_train_threshold"]
    claim(all(sel["pr_auc"] > b["pr_auc"] and sel["f1"] > b["f1"] for b in test["baselines"].values()),
          "the selected model beats every non-AI baseline on test PR-AUC and F1")
    claim(max(test["baselines"].values(), key=lambda b: b["pr_auc"]) is best_rule,
          "the minutes-since-last-train rule is the best non-AI baseline on test PR-AUC")

    # label and splits
    v["bin_min"] = f"{BIN_SEC // 60}"
    v["ratio_k"] = f"{RATIO_K:g}"
    v["excess_min"] = f"{EXCESS_S // 60}"
    for name, (lo, hi) in SPLITS.items():
        v[f"{name}_range"] = f"{day(lo)} – {day(hi)}"
        v[f"{name}_rows"] = num(ds["rows_by_split"][name])
    v["data_range"] = f"{day(SPLITS['train'][0])} – {day(SPLITS['test'][1])}"
    v["rows_total"] = num(ds["rows"])
    v["empty_days"] = num(ds["empty_lamp_dates_excluded"])
    v["excluded_bins"] = num(ds["grid_bins"] - ds["rows"])
    v["weather_missing"] = num(ds["weather_missing_rows"])
    claim(ds["weather_missing_rows"] > 0, "some windows have no weather value and are kept")
    v["no_dep_kept"] = num(ds["bins_with_no_departure_kept"])
    v["no_dep_pos"] = num(ds["of_which_labelled_1"])
    v["train_base"] = pct(ds["positive_rate_dev"]["train"])
    v["val_base"] = pct(ds["positive_rate_dev"]["val"])
    v["test_base"] = mpct(sel)
    v["test_base_d3"] = m4(sel, "base_rate")

    # label EDA
    eda = r["eda"]
    v["eda_month"] = f"{pd.Timestamp(eda['period'][0]):%B %Y}"
    v["eda_a_share"] = pct(eda["bin_level"]["prevalence"]["a_hw2x_5min"])
    v["eda_b_share"] = pct(eda["bin_level"]["prevalence"]["b_tt3min"])
    v["eda_a_kendall"] = pct(eda["kendall_mit"]["prevalence"]["a_hw2x_5min"])
    v["eda_b_kendall"] = pct(eda["kendall_mit"]["prevalence"]["b_tt3min"])
    v["eda_jaccard"] = d4(eda["bin_level"]["agreement_on_bins_with_both"]["jaccard"])

    # features
    v["n_features"] = num(len(r["frozen"]["overall"]["features"]))
    v["n_features_nolag"] = num(len(r["frozen"]["hgb_nolag"]["features"]))

    # monthly overview / schedule change
    wp = mo["weekday_planned_departures"]
    v["planned_first"], v["planned_first_month"] = num(wp["first_month_value"]), month(wp["first_month"])
    v["planned_last_train"], v["planned_last_train_month"] = num(wp["last_train_month_value"]), \
        month(wp["last_train_month"])
    claim(wp["last_train_month_value"] > wp["first_month_value"], "planned weekday service rose during training")
    v["train_month_min"] = pct(mo["by_split"]["train"]["gap_rate_min"], stored_dp=None)  # exact in monthly_overview
    v["train_month_max"] = pct(mo["by_split"]["train"]["gap_rate_max"], stored_dp=None)
    v["recent_start"] = day(r["recent"]["train_start"])
    v["recent_prauc"] = d4(r["recent"]["models"][r["recent"]["selected"]["overall"]]["pr_auc"])

    # evaluation design
    v["threshold"] = d4(r["frozen"]["overall"]["threshold"], None)
    v["evaluated_date"] = day(int(pd.Timestamp(test["evaluated_utc"]).strftime("%Y%m%d")))
    v["test_always_acc"] = m4(test["baselines"]["always_no_delay"], "accuracy")
    v["test_model_acc"] = m4(sel, "accuracy")
    claim(test["baselines"]["always_no_delay"]["accuracy"] > sel["accuracy"],
          "always-no-gap has higher accuracy than the model")
    hgb_bal = val["models"]["hgb_full_cw-balanced_leaves31"]["pr_auc"]
    hgb_none = val["models"]["hgb_full_cw-none_leaves31"]["pr_auc"]
    claim(val["selected"]["overall"] == "hgb_full_cw-none_leaves31" and hgb_none > hgb_bal,
          "validation chose no class weights for the selected model")
    v["val_hgb_bal"], v["val_hgb_none"] = d4(hgb_bal), d4(hgb_none)
    v["cont_share"] = pct(s["failure_analysis"]["missed_positives"]["share_of_all_positives_by_phase"]["continuation"])
    claim(lk["all_passed"] and lk["splits_chronological_and_disjoint"], "all leakage checks passed")
    claim(not any(lk["forbidden_columns_in_features"].values()), "no forbidden feature columns")
    v["weather_after"] = num(lk["weather_rows_after_bin_start"])
    v["trunc_days"] = num(lk["future_truncation"]["days_sampled"])
    v["trunc_rows"] = num(lk["future_truncation"]["station_dir_rows_compared"])
    v["trunc_mismatch"] = num(len(lk["future_truncation"]["mismatches"]))

    # headline results
    v["test_prauc"], v["test_f1"] = d4(sel["pr_auc"]), m4(sel, "f1")
    v["test_prec"], v["test_recall"] = m4(sel, "precision"), m4(sel, "recall")
    v["rule_prauc"], v["rule_f1"] = d4(best_rule["pr_auc"]), m4(best_rule, "f1")
    vsel = val["models"][val["selected"]["overall"]]
    v["val_prauc"], v["val_f1"] = d4(vsel["pr_auc"]), m4(vsel, "f1")
    claim(sel["pr_auc"] >= vsel["pr_auc"] and sel["f1"] >= vsel["f1"], "test scores are not below validation")
    v["test_pos"], v["test_tp"], v["test_fn"], v["test_fp"] = (num(sel["tp"] + sel["fn"]), num(sel["tp"]),
                                                               num(sel["fn"]), num(sel["fp"]))
    v["fp_per_tp"] = f"{sel['fp'] / sel['tp']:.1f}"
    sub = test["subset_gap_not_in_progress"]
    v["sub_prauc"], v["sub_rule_prauc"] = d4(sub["overall"]["pr_auc"]), d4(sub["since_last_train_threshold"]["pr_auc"])
    claim(sub["overall"]["pr_auc"] > sub["since_last_train_threshold"]["pr_auc"], "model beats rule on subset")
    v["lr_prauc"] = d4(test["models"]["logreg_full"]["pr_auc"])
    v["nolag_lr"], v["nolag_hgb"] = d4(test["models"]["logreg_nolag"]["pr_auc"]), \
        d4(test["models"]["hgb_nolag"]["pr_auc"])
    v["val_nolag_lr"], v["val_nolag_hgb"] = d4(val_entry(val, "logreg_nolag")["pr_auc"]), \
        d4(val_entry(val, "hgb_nolag")["pr_auc"])
    claim((test["models"]["logreg_nolag"]["pr_auc"] > test["models"]["hgb_nolag"]["pr_auc"])
          != (val_entry(val, "logreg_nolag")["pr_auc"] > val_entry(val, "hgb_nolag")["pr_auc"]),
          "the two no-lag models swap order between validation and test")
    nolag_best = max(test["models"]["logreg_nolag"]["pr_auc"], test["models"]["hgb_nolag"]["pr_auc"])
    v["nolag_best"] = d4(nolag_best)
    lr = test["models"]["logreg_full"]["pr_auc"]
    claim(0 < sel["pr_auc"] - lr < lr - nolag_best, "logistic regression is close behind; features matter more")
    val_lr = val_entry(val, "logreg_full")["pr_auc"]
    v["val_lr_prauc"] = d4(val_lr)
    claim(vsel["pr_auc"] > val_lr and sel["pr_auc"] > lr,
          "gradient boosting beats logistic regression on validation, and the test year keeps the order")
    claim(nolag_best < best_rule["pr_auc"], "neither model without recent operations reaches the best rule")

    # Kendall/MIT
    k = s["kendall_mit"]
    v["k_prauc"] = d4(k["all"]["model"]["pr_auc"])
    v["k_rule_prauc"] = d4(k["all"]["since_last_rule"]["pr_auc"])
    claim(abs(k["all"]["model"]["pr_auc"] - sel["pr_auc"]) < 0.02, "Kendall/MIT PR-AUC is close to the whole line")
    claim(all(x["model"]["pr_auc"] > x["since_last_rule"]["pr_auc"]
              for d in (NB, SB) for x in k["by_direction_x_time_band"][d].values()),
          "Kendall/MIT: model above the rule in every time band (figure alt text)")
    claim(k["by_direction_x_time_band"][NB][TIME_BANDS[0][0]]["model"]["precision"] < 0.5,
          "most early-morning northbound warnings at Kendall/MIT are false alarms")
    v["k_nb_base"], v["k_sb_base"] = mpct(k["by_direction"][NB]), mpct(k["by_direction"][SB])
    claim(k["by_direction"][NB]["base_rate"] > k["by_direction"][SB]["base_rate"], "Kendall NB has more gaps")
    rank = s["station_direction_rank_by_model_pr_auc"]
    v["k_nb_rank"], v["k_sb_rank"] = num(rank[f"Kendall/MIT | {NB}"]), num(rank[f"Kendall/MIT | {SB}"])
    v["n_station_dirs"] = num(len(rank))
    gnip = k["gap_not_in_progress_by_direction"]
    for d, p in ((NB, "nb"), (SB, "sb")):
        v[f"k_{p}_nip_model"] = d4(gnip[d]["model"]["pr_auc"])
        v[f"k_{p}_nip_rule"] = d4(gnip[d]["since_last_rule"]["pr_auc"])
        claim(gnip[d]["model"]["pr_auc"] > gnip[d]["since_last_rule"]["pr_auc"], f"Kendall {p} model > rule")
        bands = k["by_direction_x_time_band"][d]
        peak = max(bands, key=lambda b: bands[b]["base_rate"])
        v[f"k_{p}_peak_band"], v[f"k_{p}_peak_rate"] = esc(peak), mpct(bands[peak])
        late = TIME_BANDS[-1][0]
        v[f"k_{p}_late_recall"] = m4(bands[late]["model"], "recall")
        claim(bands[late]["model"]["recall"] == min(b["model"]["recall"] for b in bands.values()),
              f"late night is Kendall {p}'s lowest-recall band")
    v["late_band"] = esc(TIME_BANDS[-1][0])
    v["early_band"] = esc(TIME_BANDS[0][0])
    v["k_nb_early_prec"] = m4(k["by_direction_x_time_band"][NB][TIME_BANDS[0][0]]["model"], "precision")
    kd = r["kday"]
    v["kday_date"] = day(kd["service_date"], weekday=True)
    for d, p in ((NB, "nb"), (SB, "sb")):
        for f in ("gap_bins", "caught", "missed", "false_alarms"):
            v[f"kday_{p}_{f}"] = num(kd[d][f])

    # along the line
    sd = s["by_station_direction"]
    v["sb_alewife"] = pct(station_rate(sd, "Alewife", SB), stored_dp=None)
    v["sb_jfk"] = pct(station_rate(sd, "JFK/UMass", SB), stored_dp=None)
    claim(station_rate(sd, "JFK/UMass", SB) > station_rate(sd, "Alewife", SB), "SB gap rate rises along the trunk")
    lo, hi = rate_range(sd, TRUNK, NB)
    v["nb_trunk_lo"], v["nb_trunk_hi"] = pct(lo, stored_dp=None), pct(hi, stored_dp=None)
    blo, bhi = rate_range(sd, BRANCHES, NB)
    v["nb_branch_lo"], v["nb_branch_hi"] = pct(blo, stored_dp=None), pct(bhi, stored_dp=None)
    sblo, sbhi = rate_range(sd, BRANCHES, SB)
    v["sb_branch_lo"], v["sb_branch_hi"] = pct(sblo, stored_dp=None), pct(sbhi, stored_dp=None)
    claim(bhi < lo, "northbound branch stations have fewer gaps than northbound trunk stations")

    # failure analysis
    fa = s["failure_analysis"]
    ph = fa["by_phase"]
    v["cont_recall"], v["onset_recall"] = m4(ph["continuation"]["model"], "recall"), m4(ph["onset"]["model"], "recall")
    claim(ph["continuation"]["model"]["recall"] > ph["onset"]["model"]["recall"], "continuations easier than onsets")
    sudden = fa["onset_by_line_gap_share_prev30"]["0"]
    v["sudden_recall"], v["sudden_prec"] = m4(sudden["model"], "recall"), m4(sudden["model"], "precision")
    v["sudden_base"], v["sudden_n"] = mpct(sudden), num(sudden["n"])
    mp = fa["missed_positives"]
    v["missed_onset_share"] = pct(mp["share_by_phase"]["onset"])
    v["all_onset_share"] = pct(mp["share_of_all_positives_by_phase"]["onset"])
    claim(mp["share_by_phase"]["onset"] > mp["share_of_all_positives_by_phase"]["onset"],
          "onsets are over-represented among missed gaps")
    dt = fa["by_day_type"]
    v["weekday_recall"], v["weekend_recall"] = m4(dt["weekday"]["model"], "recall"), m4(dt["weekend"]["model"], "recall")
    v["holiday_recall"] = m4(dt["holiday"]["model"], "recall")
    claim(dt["weekday"]["model"]["recall"] > max(dt["weekend"]["model"]["recall"], dt["holiday"]["model"]["recall"]),
          "weekend and holiday recall below weekday")
    tb = fa["by_time_band"]
    late = TIME_BANDS[-1][0]
    others = [tb[b]["model"]["recall"] for b, _, _ in TIME_BANDS[:-1]]
    v["late_recall"], v["other_recall_lo"], v["other_recall_hi"] = (m4(tb[late]["model"], "recall"),
                                                                    d4(min(others)), d4(max(others)))
    claim(tb[late]["model"]["recall"] < min(others), "late night has the lowest recall")
    v["early_prec"] = m4(tb[TIME_BANDS[0][0]]["model"], "precision")
    claim(tb[TIME_BANDS[0][0]]["model"]["precision"] == min(x["model"]["precision"] for x in tb.values()),
          "early morning has the lowest precision")
    sn = fa["by_daily_snowfall"]
    heavy = next(k2 for k2 in sn if k2.startswith(">="))
    v["heavy_snow_cm"] = f"{HEAVY_SNOW_DAY_CM:g}"
    v["heavy_days"] = num(fa["days_per_snow_class"][heavy])
    v["heavy_base"] = mpct(sn[heavy])
    v["heavy_recall"], v["heavy_prec"] = m4(sn[heavy]["model"], "recall"), m4(sn[heavy]["model"], "precision")
    v["nosnow_recall"] = m4(sn["no snow"]["model"], "recall")
    claim(sn[heavy]["model"]["recall"] > sn["no snow"]["model"]["recall"], "heavy snow days easier than no snow")
    shown = [x for key in ("by_phase", "by_day_type", "by_time_band", "by_daily_snowfall") for x in fa[key].values()]
    claim(sn[heavy]["model"]["recall"] == max(x["model"]["recall"] for x in shown),
          "heavy snow days have the highest recall of the failure-slice figure (alt text)")
    claim(sudden["model"]["recall"] < 0.5, "the first window of a sudden gap is mostly missed")
    cold = next(k2 for k2 in fa["by_temperature"] if k2.startswith("<="))
    v["cold_c"] = f"{COLD_C:g}"
    v["cold_f1"] = m4(fa["by_temperature"][cold]["model"], "f1")
    v["all_f1"] = m4(sel, "f1")
    claim(fa["by_temperature"][cold]["model"]["f1"] > sel["f1"], "cold windows have higher F1 than overall")

    days = s["days"]
    worst = days["worst_10_by_base_rate"][0]
    prev = r["days"][r["days"].service_date == int((pd.Timestamp(str(worst["service_date"]))
                                                    - pd.Timedelta(days=1)).strftime("%Y%m%d"))]
    claim(len(prev) == 1, "the day before the worst day is a test day")
    v["worst_date"] = day(worst["service_date"], weekday=True)
    v["worst_base"], v["worst_recall"], v["worst_prec"] = mpct(worst), m4(worst, "recall"), \
        m4(worst, "precision")
    v["worst_snow"], v["worst_prev_snow"] = fmt(worst["snowfall_cm"], 2, 2), fmt(prev.snowfall_cm.iloc[0], 2, 2)
    v["worst_tmin"] = fmt(worst["tmin_c"], 1, 1)
    v["n_days"] = num(days["n_days"])
    v["day_median"] = pct(days["daily_base_rate_quantiles"]["0.5"])
    low_key = next(k2 for k2 in days if k2.startswith("lowest_recall"))
    low = days[low_key]
    hol = {h["service_date"] for h in days["holidays"]}
    weekendish = [pd.Timestamp(str(x["service_date"])).dayofweek >= 5 or x["service_date"] in hol for x in low]
    claim(all(weekendish), "all lowest-recall days are weekend days or holidays")
    v["n_low"] = num(len(low))
    v["low_min_gaps"] = re.search(r"(\d+)plus", low_key).group(1)
    v["low1_date"], v["low1_recall"] = day(low[0]["service_date"], weekday=True), m4(low[0], "recall")
    v["low2_date"], v["low2_recall"] = day(low[1]["service_date"], weekday=True), m4(low[1], "recall")
    claim(low[0]["service_date"] in hol and low[1]["service_date"] in hol, "the two lowest-recall days are holidays")

    # alerts
    pv = al["variants"][next(iter(al["variants"]))]
    v["alerts_n"] = num(al["alerts"]["selected_live_in_test_period"])
    v["alert_lead_min"] = num(LEAD_S // 60)
    v["alert_bin_share"] = pct(pv["share_of_test_bins_during_alert"])
    v["alert_gap_share"] = pct(pv["share_of_gap_bins_during_alert"])
    v["alert_no_gap_share"] = pct(1 - pv["share_of_gap_bins_during_alert"])
    dur, no = pv["all_bins"]["during alert"], pv["all_bins"]["no alert"]
    v["alert_base_in"], v["alert_base_out"] = mpct(dur), mpct(no)
    v["alert_prauc_in"], v["alert_prauc_out"] = d4(dur["model"]["pr_auc"]), d4(no["model"]["pr_auc"])
    v["alert_recall_in"], v["alert_recall_out"] = m4(dur["model"], "recall"), m4(no["model"], "recall")
    v["alert_caught_share"] = pct(pv["share_of_caught_gap_bins_during_alert"])
    v["alert_missed_share"] = pct(pv["share_of_missed_gap_bins_during_alert"])
    v["alert_missed_sudden_share"] = pct(pv["share_of_missed_sudden_onset_bins_during_alert"])
    v["alert_missed_sudden_none"] = pct(1 - pv["share_of_missed_sudden_onset_bins_during_alert"])
    sdur, snon = pv["sudden_onset_bins"]["during alert"], pv["sudden_onset_bins"]["no alert"]
    v["sudden_alert_recall"], v["sudden_noalert_recall"] = m4(sdur["model"], "recall"), m4(snon["model"], "recall")
    claim(abs(sdur["model"]["recall"] - snon["model"]["recall"]) < 0.02, "sudden-onset recall similar with/without")
    others_v = [x for name, x in al["variants"].items() if x is not pv]
    claim(all(x["share_of_gap_bins_during_alert"] < 0.5 and x["share_of_missed_sudden_onset_bins_during_alert"] < 0.5
              for x in others_v), "sensitivity variants agree: most gaps and missed sudden onsets have no alert")
    ex = al["examples"]["most_missed_onsets"]
    v["ex1_hours"] = fmt(ex[0]["live_h"], 0, 2)
    claim(ex[0]["live_h"] > 24, "the first fixed-rule example is a long alert")

    # data quality
    dq = s["data_quality"]
    ps = next(x for x in dq["flagged_station_direction_days"]
              if x["split"] == "test" and x["station"] == "Park Street" and x["direction"] == SB)
    v["dq_first"], v["dq_days"] = day(ps["first"]), num(ps["days"])
    other = [x for x in dq["flagged_station_direction_days"] if x["split"] == "test" and x is not ps]
    claim(len(other) == 1 and other[0]["station"] == "Quincy Adams" and other[0]["direction"] == NB
          and other[0]["days"] == 1, "the only other flagged test station-day is one day at Quincy Adams northbound")
    v["dq_rows"] = num(dq["test_rows_flagged"])
    v["dq_base"] = mpct(dq["test_flagged_rows_metrics"])
    ex_ = dq["test_excluding_flagged"]
    v["dq_ex_prauc"], v["dq_ex_f1"] = d4(ex_["model"]["pr_auc"]), m4(ex_["model"], "f1")
    v["dq_ex_rule_prauc"] = d4(ex_["since_last_rule"]["pr_auc"])
    pk = sd[f"Park Street | {SB}"]["excluding_dq_flagged_days"]
    v["dq_park_base"], v["dq_park_prauc"] = mpct(pk), d4(pk["model"]["pr_auc"])

    # repository / byline
    v["repo_link"] = (f"<a href=\"{esc(REPO_URL)}\">the project repository</a>" if REPO_URL
                      else "the project repository")
    v["byline"] = f"<p class=\"byline\">{esc(AUTHOR)}</p>" if AUTHOR else ""

    # source links: the same URLs the download scripts use
    v["url_lamp_index"], v["url_gtfs"], v["url_alerts"] = esc(LAMP_INDEX_URL), esc(GTFS_URL), esc(ALERTS_URL)
    v["url_license"] = esc(LICENSE_URL)
    return v


def build(tag: str = "main", out: Path = DOCS) -> Path:
    r = load_inputs(tag)
    v = collect(r, tag)
    v["table_test"], v["table_confusion"], v["table_subset"] = test_table(r), confusion_table(r), subset_table(r)
    v["table_kendall"], v["table_kendall_bands"] = kendall_table(r), kendall_band_table(r)
    v["table_failure"] = failure_table(r)
    v["table_alerts"], v["table_causes"], v["table_alert_examples"] = alert_tables(r)
    v["tag"] = tag
    page = render(SITE_TEMPLATE.read_text(), v)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    for f in FIGURES:
        name = f.format(tag=tag)
        src = RESULTS / "figures" / name
        if not src.exists():
            raise FileNotFoundError(f"figure missing: {src.relative_to(ROOT)}")
        shutil.copyfile(src, out / "figures" / name)
    shutil.copyfile(SITE_CSS, out / "style.css")
    (out / ".nojekyll").write_text("")
    (out / "index.html").write_text(page)
    return out / "index.html"


PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")


def render(template: str, values: dict[str, str]) -> str:
    """Fill {{name}} placeholders; fail on unknown placeholders and on values the template never uses."""
    used: set[str] = set()

    def sub(m: re.Match) -> str:
        key = m.group(1)
        if key not in values:
            raise KeyError(f"template placeholder without a value: {key}")
        used.add(key)
        return values[key]

    out = PLACEHOLDER.sub(sub, template)
    unused = set(values) - used
    if unused:
        raise KeyError(f"values never used by the template: {sorted(unused)}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    path = build(a.tag)
    print(f"wrote {path.relative_to(ROOT)}")
    if not REPO_URL:
        print("note: REPO_URL is not set in src/build_site.py; the page has no repository link yet")


if __name__ == "__main__":
    main()

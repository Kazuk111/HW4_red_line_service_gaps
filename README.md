# Predicting MBTA Red Line service gaps

For each Red Line station, direction and 30-minute window, the model predicts whether riders will face a
**service gap**: a train headway at least 2× the planned headway *and* at least 5 minutes longer than planned.
It is evaluated on a later time period than it was trained on and compared against non-AI baselines.
Design decisions and the alternatives considered are logged in [`DECISIONS.md`](DECISIONS.md).

> Status: work in progress. The pipeline, the one-time test evaluation, the Phase 2 analysis (Kendall/MIT and
> failure analysis), the post-hoc comparison with MBTA service alerts and a first version of the webpage
> (`docs/`) are done. The webpage is not published yet and has no repository link (`REPO_URL` in
> `src/build_site.py`).

## Data sources
| Data | Source | License / terms |
|---|---|---|
| Subway performance (actual departures, headways) | MBTA LAMP, <https://performancedata.mbta.com> (`subway-on-time-performance-v1`), code <https://github.com/mbta/lamp> | MassDOT Developers License Agreement |
| Published schedules (GTFS archive) | MBTA LAMP, `lamp/gtfs_archive/YYYY/*.parquet` | MassDOT Developers License Agreement |
| Service alerts archive (post-hoc failure analysis only, never a model input) | MBTA LAMP, `lamp/tableau/alerts/LAMP_RT_ALERTS.parquet` | MassDOT Developers License Agreement |
| Hourly weather, Boston | Open-Meteo historical weather API, <https://open-meteo.com/en/docs/historical-weather-api> | CC BY 4.0 |

No API keys are needed. Raw data is **not** committed (`.gitignore`); the scripts below re-download it.

### Evaluation data included in the repository
Two derived files are committed so the results can be checked without the ~1.9 GB download:

| File | Contents |
|---|---|
| `data/processed/dataset.parquet` | The labelled table: one row per station, direction and 30-minute window (2024-01-01 – 2026-11-30), all model inputs, the label and the split. Written by `python -m src.dataset`. |
| `data/processed/test_predictions_main.parquet` | The test-year scores of every baseline and model, written once by `python -m src.evaluate_test` (DECISIONS.md D16). |

Both are derived from MBTA data (MassDOT Developers License Agreement) and include Open-Meteo weather values
(Weather data by Open-Meteo.com, CC BY 4.0). `data/sample/` holds one training-period day for the unit tests.

### Quick check without downloading
Recompute every test metric from the stored predictions and compare with `results/test_metrics_main.json` (no
model is run, so the test set is not scored again):
```bash
python -m src.verify_test --tag main
```
Retrain the baselines and models from the committed dataset (step 4 below) and rebuild the webpage from the
committed results (step 8, second command). Steps 2, 6 and 7 need the raw downloads.

## Reproduce
Python 3.11. Run all commands from the repository root.

```bash
python3.11 -m venv ~/.venvs/hw4-mbta
```
```bash
~/.venvs/hw4-mbta/bin/pip install -r requirements.txt
```
```bash
source ~/.venvs/hw4-mbta/bin/activate
```

1. Download (~1.5 GB LAMP + ~250 MB GTFS + weather + 135 MB alerts; files already on disk are skipped):
```bash
python -m src.download_lamp --start 2024-01-01 --end 2026-11-30
```
```bash
python -m src.download_gtfs --years 2024 2025 2026
```
```bash
python -m src.download_weather --start 2024-01-01 --end 2026-11-30
```
```bash
python -m src.download_alerts
```
2. Pre-process (planned schedule, actual departures, labelled feature table):
```bash
python -m src.schedule --start 2024-01-01 --end 2026-11-30
```
```bash
python -m src.departures --start 2024-01-01 --end 2026-11-30
```
```bash
python -m src.dataset
```
3. Leakage checks and unit tests:
```bash
python -m src.leak_checks
```
```bash
python -m pytest
```
4. Train baselines and models; select on validation (`results/val_metrics_main.json`, `models/main/frozen.json`),
   then draw the validation PR curves and per-station metrics:
```bash
python -m src.train --tag main
```
```bash
python -m src.report_val --tag main
```
   Optional comparison run trained only on the post-Dec-2024 schedule (see DECISIONS.md D13):
```bash
python -m src.train --tag recent --train-start 20241201
```
5. One-time test evaluation with the frozen models (`results/test_metrics_main.json`). This was run once, on
   2026-12-01; the script refuses to overwrite existing results. To check the numbers, use
   `python -m src.verify_test --tag main` instead.
```bash
python -m src.evaluate_test --tag main
```
6. Phase 2: slice the stored test predictions (Kendall/MIT by direction and time of day, every station, failure
   analysis, data-quality check; `results/test_slices_main.json`, `results/test_days_main.csv`), then draw the
   test-period figures (`results/figures/test_*_main.png`, `kendall_*_main.png`). Nothing is retrained.
```bash
python -m src.analyze_test --tag main
```
```bash
python -m src.report_test --tag main
```
7. Post hoc: match the stored test predictions to unplanned MBTA disruption alerts (rules fixed in DECISIONS.md D19;
   `results/test_alerts_main.json`). The alert archive is a live file, so a later download can contain more alerts;
   the copy used here (retrieved 2026-12-02 05:19 UTC, SHA-256
   `a1e4f26343305bdc60e2ee17e71b3d6cc701f6ac4f984233abe38420a7b9f6ab`) is recorded under `source.alerts` in the
   results file.
```bash
python -m src.analyze_alerts --tag main
```
8. Webpage (`docs/`, served by GitHub Pages from the `docs/` folder). First the month-by-month overview figure,
   then the page itself. Every number on the page is filled in from `results/` by `src/build_site.py`; do not edit
   `docs/index.html` by hand (edit `src/site_template.html` and rebuild).
```bash
python -m src.report_overview
```
```bash
python -m src.build_site --tag main
```

Exploratory label comparison used to choose the label (Feb 2025, training period only):
```bash
python -m scripts.eda_label_candidates --start 2025-02-01 --end 2025-02-28
```

## Repository layout
```
src/        download, preprocessing, features, training, evaluation
scripts/    exploratory analyses
tests/      unit tests (labels, time split, no-future-leak, error handling)
results/    metrics JSON and figures used on the webpage
docs/       GitHub Pages site (generated by src/build_site.py)
data/       raw/ is created by the download scripts (git-ignored); processed/ holds the two committed
            evaluation files; sample/ is a one-day sample for the unit tests
```

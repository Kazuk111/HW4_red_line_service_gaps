# DECISIONS.md

Running log of non-obvious decisions, alternatives considered, and points the project owner
corrected or rejected. Status values: **proposed** (awaiting owner), **confirmed**, **overridden by owner**.
All numbers below come from files in `results/` (path given next to each number).

---

## D1. Primary data source: MBTA LAMP subway performance files — *confirmed 2026-12-01*
- Source: <https://performancedata.mbta.com>, files `lamp/subway-on-time-performance-v1/YYYY-MM-DD-...parquet`,
  file list in `index.csv`. Code and data dictionary: <https://github.com/mbta/lamp> (`Data_Dictionary.md`).
  License: MassDOT Developers License Agreement.
- One row = one (trip, stop) pair per service date, all subway lines. 29 columns; the schema was identical in the
  2024-11-21, 2026-11-18 and 2026-11-22 files (2026-11 files used for **schema inspection only**, see D3).
- Coverage: 2,634 service dates from 2019-09-15 to 2026-12-01 (`data/raw/lamp/index.csv`).
- Why LAMP over the MBTA Open Data Portal CSVs: one source gives both candidate labels (actual headway and
  station-to-station travel time) plus the planned values, partitioned by day, with a stable schema.
  The Open Data CSVs were **not** inspected; they would only be needed for pre-2019 history.

## D2. Empty LAMP files are data outages, not "no delay" — *implemented*
- 33 of 2,634 daily files contain 0 rows (e.g. 2024-11-08..11, 2024-12-24..26, 2025-11-27).
  The schema is still present, so a naive pipeline would read them silently.
- Decision: skip these days and print them (`src/lamp_io.load_days`). They must never be labelled "no delay".
- Same treatment for 2026-01-06: it is absent from LAMP's `index.csv` (never published). In the modelling range
  2024-01-01..2026-11-30 this gives 33 excluded days in total, listed in `data/processed/lamp_empty_dates.txt`.

## D3. Label thresholds are chosen on a training-period month — *confirmed 2026-12-01*
- The label EDA uses **Feb 2025** only (`results/eda/label_candidates_2025-02-01_2025-02-28.json`).
- Reason: any reasonable time split will put late 2026 in the test set. Choosing thresholds by looking at test-period
  data would be a quiet form of leakage. The 2026-11 sample days were opened only to check the schema and null rates.

## D4. Delay label — headway-based (a) recommended over travel-time-based (b) — *confirmed 2026-12-01*
Proposed definition: for each (service date, Red Line station, direction, 30-minute clock bin), label = 1 if any train
departing that station in that direction during the bin had **headway ≥ 2 × planned headway AND ≥ planned + 5 min**.

Evidence (Feb 2025, Red Line, 169,265 rows, 11,418 trips):

| | (a) headway gap | (b) segment travel time ≥ usual + 3 min |
|---|---|---|
| Event-level positive share | 7.2% (ratio ≥ 2) | 1.8% |
| 30-min bin positive share | 24.8% | 4.7% |
| Kendall/MIT bin positive share | 30.5% | 0.3% |
| Usable rows | 83.4% | 93.2% |

- **Rider meaning.** (a) is the platform wait ("the next train isn't coming"). In (b), the 95th percentile of
  excess over the usual time is only 1.4 min per segment. MBTA's own subway "wait time reliability" metric is also
  headway-based (share of riders who waited no longer than the scheduled interval, as described in the
  2017 MASSPIRG report; the current MBTA definition has not been re-checked).
- **Class balance.** (a) is a minority class that can still be learned. With (b), Kendall/MIT has almost no positives,
  so the Phase-2 deep dive could not be evaluated.
- **Data quality of (b).** The schedule can't serve as the reference: GTFS segment times are whole minutes and appear
  to include dwell, and 86.2% of actual segment times are *faster* than scheduled. (b) therefore needs a
  "usual time" reference built from history. Its positives cluster at terminal approaches (Braintree 21.7%,
  Alewife 17.7%) and Harvard (16.3%). That looks like terminal holding or layout effects, not rider-facing delay.
- **Low overlap.** Jaccard between the two bin labels is 0.05. They measure different things, and most headway gaps
  are not caused by a slow segment at that station.
- Sensitivity of the 30-min/2× choice (bin share positive): 15-min bins 14.1%, 60-min bins 38.6%;
  ratio ≥ 3 with 30-min bins 3.9%.
- Known caveats of (a): (i) at trunk stations, uneven interleaving of the Ashmont and Braintree branches creates gaps
  even when each branch runs on time. Riders still experience these gaps, but part of the signal is structural.
  (ii) A gap is counted in the bin where the train that ends it departs.
  (iii) Planned closures with shuttle buses produce *no* rows. Those bins must be excluded, not labelled 0.

## D5. Schedule lateness (actual vs scheduled arrival) rejected as a label — *confirmed 2026-12-01*
- 25.1% of Red Line rows belong to `ADDED-*` trips (not in the published schedule). In the 2026-11-18 schema-inspection
  file, LAMP matched them to planned trips hours away (median "lateness" −180 min; ad-hoc check, not saved to `results/`
  on purpose, because that date is in the likely test period).
- Even for scheduled trips (Feb 2025), median lateness grows from 0.2 min at the first stop to 10.9 min at the last stop.
  Whether that reflects real running time or trip-matching artefacts is unresolved. Either way it is not a
  trustworthy label without more work, and riders on frequent service care about the wait more than the timetable.

## D6. Planned headway must come from the published schedule, not LAMP's per-row value — *confirmed 2026-12-01*
- `scheduled_headway_trunk` is attached via the (unreliable) trip match, so for ADDED trips it describes the wrong time of day.
- EDA workaround: median scheduled headway of non-ADDED trips per (date, station, direction, 30-min bin).
  On scheduled trips this matches LAMP's own value exactly 72.5% of the time (p90 absolute difference 1 min).
  However, it is missing for 10.3% of rows.
- Pipeline proposal: compute planned departures per station and date from the LAMP GTFS archive
  (`lamp/gtfs_archive/YYYY/*.parquet`). It is published in advance, so the planned headway is also a legitimate input feature.

## D7. Terminal-station arrivals have no headway — *implemented in EDA*
- Arriving trains at a terminal (e.g. northbound at Alewife) have no departure, so headway is 100% null for that direction.
  For the departing direction the null rate is 1.6–11.9%, and at non-terminal stations it is 1.0%.
- Decision: only the departing direction is labelled at terminals.

---

## D8. Prediction setting and baselines — *confirmed 2026-12-01*
- Task: at the start `t` of a 30-min bin, predict whether that bin will be labelled 1 (D4) for one station and direction.
- Main model uses lag features known at `t`. A no-lag model (calendar + schedule + weather only, i.e. a "planning" use)
  is reported as an ablation.
- Non-AI baselines: (i) always "no delay"; (ii) historical delay rate by line × time of day × day of week, computed on the
  training set only; (iii) **persistence**: predict 1 if the same station and direction had a gap in the previous 30 min.
  (iii) was added because (ii) ignores recent information, which would make a lag-based model look unfairly good.

## D9. Time split — *confirmed 2026-12-01*
- Train 2024-01-01..2025-05-31, validation 2025-06-01..2025-11-30, test 2025-12-01..2026-11-30.
- The test period covers a full year including one winter, so snow-day failures can be analysed.
- Data before 2024 is excluded because operating conditions differed. That claim still needs a source before it goes
  on the webpage.
- Test-set metrics are computed only once the model, features and threshold are frozen on validation.

## D10. Input features — *confirmed 2026-12-01*
- Calendar: station, direction, 30-min time-of-day bin, day of week, month, holiday flag (US federal + Massachusetts).
- Schedule (published in advance): planned headway and planned number of departures in the bin, from the GTFS archive (D6).
- Weather: Open-Meteo hourly archive at the hour boundary at or before `t` (temperature, precipitation, rain, snowfall,
  snow depth, wind). These are **actual** values, not forecasts, which is a known limitation.
- Lags (strictly before `t`): gaps in the previous 30/60 min at this station and direction, minutes since the last
  departure, departures in the last 30 min, and line-wide share of station-directions with a gap in the last 30 min.
- Not used: occupancy (mostly missing), vehicle ids, ADDED-trip flag.

## D11. Label edge cases (implementation of D4) — *implemented, for owner review*
- The bin grid comes from the **published schedule** (bins with ≥1 planned departure). The planned headway of a bin is
  the median gap between consecutive planned departures in it.
- A bin with planned service but *no* observed departure gets label 1 if it lies inside a gap that meets the D4
  thresholds. Under the literal D4 wording ("a train departing in the bin") such bins would have no label, and the
  worst disruptions would silently drop out.
- Excluded as unobservable (never labelled 0):
  - station-direction-days with no observed departure (closure or data gap);
  - bins entirely before the first or after the last observed departure of that station-direction-day;
  - bins in which the whole line shows no departure (feed outage);
  - days whose LAMP file is empty (D2).
  Counts are in `results/dataset_summary.json`.
- Departure time = first "in transit to next stop" report. Departure times computed this way reproduce LAMP's
  `headway_trunk_seconds` (99.9% within 30 s on Feb 2025).

## D12. Modelling protocol — *implemented, for owner review*
- Fit on train only. Choose hyper-parameters by validation **PR-AUC**, then choose the decision threshold on validation
  by **max F1**. The model is *not* refit on train+val, so the threshold matches the model it was tuned for.
- Small grids:
  - Logistic regression: one-hot encoding, log1p on skewed features, imputation with missing-indicators.
  - HistGradientBoosting: 31/63 leaves, 300 iterations, no early stopping. Early stopping would carve out a random
    internal split.
  - Both families try `class_weight` ∈ {none, balanced}. The class-weight choice is decided by validation, not assumed.
- `src.train` never loads test rows. `src.evaluate_test` scores the test split once with the frozen models and
  thresholds, and refuses to overwrite an earlier run without `--force`.

## D13. Schedule regime change inside the training period — *D9 kept; test run approved on the main split 2026-12-01*
- Planned weekday Red Line departures (GTFS) rose from 4,388 (Jan 2024) to 7,424 (Sep 2025). Kendall/MIT southbound
  08:00–08:30 planned headway fell from 8 to 4.5 min. The label's positive rate moved with it:
  about 6–12% per month in Jan–Nov 2024, then 16–26% from Dec 2024 on.
  Train overall is 13.4% and validation is 20.0% (`results/dataset_summary.json`).
- Test on validation only: retraining on Dec 2024–May 2025 (the post-change months) gives the same best-model PR-AUC
  (0.615 vs 0.616 for the D9 split; `results/val_metrics_recent.json` vs `val_metrics_main.json`).
  The planned-headway and lag features appear to absorb the shift.
- Recommendation: keep the confirmed D9 split. Report the shift as a limitation and as context for the base rates.

## D14. Two extra non-AI baselines built on "time since the last train" — *confirmed 2026-12-01*
- Found while checking validation results. If, at the bin start, the time since the last departure already meets the
  label thresholds, the label is essentially certain: precision 0.996 on validation, but recall only 0.118.
  A one-threshold rule on (minutes since last train ÷ planned headway) reaches PR-AUC 0.49 / F1 0.43 on validation.
  That beats the historical-rate (0.25 / 0.36) and persistence (0.23 / 0.30) baselines.
- Proposal: include both rules as non-AI baselines in the final comparison. Also report every method on the subset of
  bins where a gap is *not* already in progress. On that subset (validation), the best model's PR-AUC is 0.50 vs
  0.36 for the rule and 0.23 for the historical rate. Without this, the lag model's advantage would be overstated.

## D15. Validation outcome (selection frozen in `models/main/frozen.json`) — *accepted; test run approved 2026-12-01*
- Selected: HistGradientBoosting with lags, 31 leaves, no class weights. Validation PR-AUC 0.616, ROC-AUC 0.833,
  F1 0.552 (precision 0.483, recall 0.646) at threshold 0.294.
  Its accuracy (0.791) is *below* always-"no delay" (0.800), which shows why accuracy is not used.
- Logistic regression with lags: PR-AUC 0.589. Without lags: gradient boosting 0.375, logistic regression 0.356.
- Class weights: "balanced" did not improve validation PR-AUC for the lag models; it was chosen only for the no-lag
  gradient boosting (0.375 vs 0.370).

## D16. One-time test evaluation — *done 2026-12-01 20:13 UTC* (`results/test_metrics_main.json`)
- Run once with the frozen models and validation thresholds, after the owner approved. Nothing was changed afterwards.
- Test: 555,862 bins, 2025-12-01..2026-11-30, base rate 20.7% (validation 20.0%).
- Selected model (gradient boosting with lags): PR-AUC 0.636, ROC-AUC 0.836, F1 0.558 (precision 0.474,
  recall 0.677). On validation it scored PR-AUC 0.616 and F1 0.552, so it did not degrade.
- Best non-AI baseline, the minutes-since-last-train rule: PR-AUC 0.521, F1 0.454.
  Historical rate: 0.246 / 0.366. Persistence: 0.244 / 0.319. Always "no delay": accuracy 0.793, F1 0.
- Bins where a gap is *not* already in progress (n = 539,427, base rate 18.3%): model PR-AUC 0.506 / F1 0.500,
  rule 0.371 / 0.356, historical 0.218 / 0.334.
- No-lag ablation: logistic regression 0.387 and gradient boosting 0.364 on test. This is the reverse of their
  validation order (0.356 vs 0.375), so the difference between the two no-lag models is not reliable.

## D17. Phase 2 protocol: Kendall/MIT deep dive and failure analysis on the stored test predictions — *started 2026-12-01 (owner: "Yes, start Phase 2")*
- Source: `data/processed/test_predictions_main.parquet`, written by the one-time test run (D16). Nothing is retrained
  and no model, threshold or feature changes because of these slices. They are descriptive (after the fact).
  `src.analyze_test` first recomputes the overall test metrics from this file and stops if they differ from
  `results/test_metrics_main.json`.
- Training stays on all Red Line stations. Kendall/MIT (`place-knncl`) is an evaluation slice, by direction
  (southbound = toward Ashmont/Braintree, northbound = toward Alewife) and by time band.
- Slice definitions, fixed here **before** any slice result was computed:
  - Time bands (by departure clock time of the 30-min bin): early 05:00–07:00, AM peak 07:00–09:30,
    midday 09:30–16:00, PM peak 16:00–18:30, evening 18:30–21:00, late 21:00–close.
  - Daily snowfall (Open-Meteo, sum over the calendar date): none, < 2.5 cm, 2.5–10 cm, ≥ 10 cm (about 1 and 4 inches).
  - Hourly rain at the bin's hour ≥ 2.5 mm/h; temperature ≤ −10 °C or ≥ 30 °C.
  - Gap phase (uses the previous bin's *label*, so analysis only, never a feature): "continuation" if the same
    station-direction was labelled 1 in the previous bin, "onset" if it was labelled 0.
- Station comparison: PR-AUC depends on the base rate, so each station-direction also gets PR-AUC ÷ base rate ("lift").
- Example day for the Kendall/MIT timeline figure, picked by rule (not by eye), to avoid cherry-picking: the
  non-holiday weekday, with no D18 data-quality flag on any station that day, whose Kendall/MIT gap-bin count is
  closest to the weekday median. Ties go to the earliest date.
- Results (`results/test_slices_main.json`, `results/test_days_main.csv`, `results/kendall_day_example_main.json`,
  figures `results/figures/test_*_main.png`, `kendall_*_main.png`):
  - **Kendall/MIT** (27,022 bins, base rate 0.263): model PR-AUC 0.626 / F1 0.542, vs the since-last-train rule
    0.531 / 0.434 and the historical rate 0.307 / 0.432. That is close to the whole line (0.636 / 0.558).
    By model PR-AUC, Kendall/MIT ranks 19th (northbound) and 30th (southbound) of 41 station-directions.
  - **Direction:** northbound has more gaps (base rate 0.313) than southbound (0.214). Model: northbound 0.640 / 0.558,
    southbound 0.601 / 0.518. On bins without a gap already in progress, the model still beats the rule in both
    directions: northbound 0.528 / 0.513 vs 0.443 / 0.354, southbound 0.487 / 0.466 vs 0.357 / 0.328.
  - **Kendall/MIT by time:** gaps are most common at the PM peak northbound (0.371) and in the evening southbound
    (0.255), and least common in the early morning (0.229 / 0.150).
    The weakest band is 21:00–close, with recall 0.455 (northbound) and 0.499 (southbound). Early-morning
    northbound precision is low (0.306).
  - **Along the line (descriptive):** the southbound base rate rises from Alewife (0.155) to JFK/UMass (0.373),
    except at Park Street (see D18). Northbound trunk stations sit at 0.28–0.33. Branch stations are lower
    (northbound 0.07–0.09, southbound 0.14–0.17). The pattern fits gaps building up along a trip, but that
    explanation is a hypothesis; it was not tested.
  - **Failure analysis (all stations):**
    - Recall is 0.757 when the gap continues from the previous bin, but 0.637 at onsets. At onsets with no
      line-wide gap just before, recall is 0.323 and precision 0.258. Onsets are 74.0% of missed gaps but 65.9% of
      all gaps.
    - By day type, recall is 0.728 on weekdays, 0.467 on weekends and 0.561 on holidays. All 10 lowest-recall days
      that had at least 200 gap bins are weekends or holiday Mondays (e.g. 2026-02-16 recall 0.245, 2026-10-12 0.270).
    - By time of day, recall at 21:00–close is 0.544, against 0.69–0.72 in other bands.
  - **Snow and cold are not where it fails.** On the 2 days with ≥ 10 cm of snow the base rate is 0.576, with
    recall 0.917 and precision 0.747. The worst day, Mon 2026-01-26 (6.9 cm of snow the day after 23.2 cm,
    minimum −11.4 °C), had gaps in 93.5% of bins; recall was 0.980 and precision 0.945. Once the line is disrupted,
    the lag features carry the signal.
  - Example day (rule above): Wed 2025-12-03 at Kendall/MIT. Northbound: 13 gap bins, 11 caught, 2 missed,
    13 false alarms. Southbound: 11 gap bins, 9 caught, 2 missed, 10 false alarms.

## D18. Missing LAMP headways at Park Street southbound from 2026-08-13 — *decided 2026-12-02: option (a) (owner)*
- Found during the D17 station comparison: Park Street southbound has a base rate of 0.188, below both neighbours,
  while its departures are recorded normally. From 2026-08-13 to 2026-11-30, LAMP's `headway_trunk_seconds` is
  missing for > 50% (in practice ≈ 99%) of its departures. The label uses that column (D11), so a departure without
  it can never be flagged, and those bins are labelled 0 whatever the service was.
- Rule added to `src.analyze_test`: flag a station-direction-day when > 50% of its departures (after the first one
  of the day) lack LAMP's headway. The rule was written *after* seeing Park Street, so it is a diagnostic, not a
  pre-registered exclusion. Flagged: 109 test days at Park Street southbound plus 1 at Quincy Adams northbound
  (2026-11-07), 14 station-days in train and 1 in validation.
- Effect (sensitivity only; the frozen result is unchanged): the 4,331 flagged test rows have a base rate of 0.017.
  Without them, the model scores PR-AUC 0.644 / F1 0.562 (headline 0.636 / 0.558). The rule scores
  0.524 / 0.455, historical 0.248 / 0.368, persistence 0.245 / 0.319. Park Street southbound on unaffected days:
  base rate 0.267, model 0.699 / 0.577.
- Options for the owner:
  (a) keep the one-time test result as the headline and report this sensitivity as a data-quality limitation; or
  (b) make the label fall back to our own departure-time differences when LAMP's value is missing. (They agree within
  30 s for 99.7% of departures where both exist, D11.) Then rebuild, retrain and score the test set a **second**
  time, and disclose that.
  Recommendation: (a). The change in headline numbers is small. Option (b) would re-use the test set after
  seeing test-period slices.
- **Decision (owner, 2026-12-02): (a).** The headline stays as in D16 (PR-AUC 0.636 / F1 0.558) and the test set
  is not scored again. Labels, features, models and thresholds are unchanged, so the flagged train and validation
  station-days stay in as they were. The README and the webpage must show the sensitivity numbers above next to the
  headline and list the missing headways as a data-quality limitation.

## D19. Post-hoc explanation of test failures with MBTA service alerts — *download approved by owner 2026-12-02; rule fixed before any match result was computed*
- Why: the failure analysis must show sudden incidents with concrete examples. D17 could only use a proxy ("a gap
  starts while the line was quiet") and could not say what happened. MBTA's alert archive names the incident.
- Data: LAMP `LAMP_RT_ALERTS.parquet` (`python -m src.download_alerts`; size, SHA-256 and retrieval time are in
  `data/raw/alerts/LAMP_RT_ALERTS.meta.json`). One row per alert version × active period × informed entity.
  Times are taken from the `*_timestamp` (Unix) columns and converted to America/New_York.
- **Alerts are never model inputs.** They are published after an incident starts. Nothing is retrained, no threshold
  changes, and the test set is not scored again. This only slices the stored D16 predictions, like D17.
- What was looked at before fixing the rule: the alert file only (columns, effect and cause codes, durations, scope,
  sample headers). No alert was matched to a test bin or label before the rule below was written.
- **Selected alerts ("unplanned disruption alerts")**: Red Line (`informed_entity.route_id == "Red"`); the alert's
  first version has `alert_lifecycle == "NEW"` (planned work is announced as UPCOMING); some version has
  `effect_detail` in {DELAY, SHUTTLE, SUSPENSION, STATION_CLOSURE}. Accessibility, parking, bike and notice
  alerts drop out by this rule.
- **When an alert is live**: from its first `created_timestamp` to its `closed_timestamp` (latest version's
  `last_modified_timestamp` if never closed). Alerts live for more than 48 h are excluded as standing notices; on the
  alert file this removes two nightly signal-work notices (231 h and 394 h).
- **Where it applies**: to every Red Line station when some informed entity has no stop (route-wide); otherwise to the
  parent stations of its informed stops (GTFS `stops.parquet`). Direction is ignored: 504 of the 645 Red Line DELAY
  alerts created between 2025-11-15 and 2026-11-30 carry no direction.
- **Matching a test bin**: bin window = service-date local midnight + `bin` × 30 min (elapsed seconds, the same
  convention as `dep_sec`), 30 min long. The bin is "during an alert" if a selected alert that applies to its
  station is live at any time from the start of the bin to 30 min after the bin ends; equivalently, the alert's
  start is moved 30 min earlier. (Alerts are posted after the incident starts, so this 30-min lead is the primary
  variant.) Two sensitivity variants: *strict* (no lead) and *line* (any selected
  alert live on the Red Line, ignoring scope). When several alerts match a bin, the one created first gives its cause.
- **Cause groups** (latest version's `cause_detail`): disabled train (DISABLED_TRAIN); infrastructure
  (SIGNAL_PROBLEM, SWITCH_PROBLEM, TRACK_PROBLEM, POWER_PROBLEM, SINGLE_TRACKING, ELECTRICAL_WORK, TRACK_WORK,
  MAINTENANCE, CONSTRUCTION); medical emergency (MEDICAL_EMERGENCY); police / fire (POLICE_ACTIVITY,
  POLICE_ACTION, FIRE, FIRE_DEPARTMENT_ACTIVITY); weather (WEATHER); other / unknown (everything else).
- **Outputs fixed in advance** (`results/test_alerts_main.json`): share of test bins and of gap bins during an
  alert; frozen-threshold metrics of all methods with vs without an alert; the same for gap onsets and for "sudden"
  onsets (onset with no line-wide gap in the previous 30 min, D17); share of missed vs caught gaps during an alert;
  model recall by cause group; alerts live on the 10 worst days (D17). Concrete examples by fixed rule: the 5 alerts
  with the most missed onset bins (ties: earliest created), and the 3 alerts with the most Kendall/MIT gap bins.
- Limitations stated up front: no alert does not mean no incident; alert end times are when MBTA closed the alert, not
  when service recovered; alert scope is as MBTA tagged it (of the selected alerts live in the test period, 55 of the 151 whose
  header says "Branch" are tagged route-wide);
  this analysis was added after seeing test results, so it explains failures but does not re-evaluate the model.
- Results (`results/test_alerts_main.json`, primary variant unless noted):
  - 624 selected alerts were live in the test period (496 tagged route-wide). By cause group: disabled train 297,
    infrastructure 129, police / fire 75, medical emergency 72, other / unknown 48, weather 3. One alert's latest
    cause is SNOW, a code missing from the fixed groups; per the rule it stays in "other / unknown".
  - 17.0% of test bins and 32.8% of gap bins fall during an alert. The gap rate is 0.400 during an alert and 0.168
    without, so the matching picks up real disruptions, but two thirds of gap bins have no unplanned alert.
  - Model during vs without an alert: PR-AUC 0.806 vs 0.543, F1 0.703 vs 0.495, recall 0.786 vs 0.624. The
    since-last-train rule: PR-AUC 0.729 vs 0.435.
  - 38.1% of caught gap bins but only 21.8% of missed gap bins are during an alert; for missed "sudden" onsets
    (D17 proxy) it is 13.5%. So most of what the model misses, and most sudden onsets, were never announced as
    incidents.
  - Sudden onsets: recall 0.323 with an alert (865 gap bins) and 0.323 without (5,555); precision 0.460 vs 0.241.
    Knowing an incident was announced does not help catch the first 30 minutes of a gap, as expected for a model
    that only sees the past.
  - The strict and line variants point the same way (gap bins during an alert 29.1% / 34.8%; missed sudden onsets
    during an alert 10.8% / 14.3%).
  - Model recall on gap bins by cause: disabled train 0.759, infrastructure 0.806, medical emergency 0.743,
    police / fire 0.682, weather 0.920, other / unknown 0.866.
  - Fixed-rule examples (most missed onset bins): #1 is a 43.7-h Braintree-branch signal alert (Sat-Sun 24-25 Oct
    2026) tagged route-wide; its latest version describes signal maintenance, so it is a weak example of a sudden
    incident. The rule favours long alerts; it was kept as fixed. #3-#5 are short incidents: a disabled train at
    Park Street (Sat 31 Oct 2026, recall 0.500), a disabled train at Broadway (Tue 29 Sep 2026 evening, recall
    0.465), police activity at Kendall/MIT (Sun 11 Oct 2026 evening, recall 0.246; 0 of 4 Kendall gap bins).
    *Correction 2026-12-02:* an earlier version of this line called #3-#5 "short incidents". They were live 4.55 h to
    7.01 h, so "single incidents" is the accurate word; #2 (a signal issue at Charles/MGH, Tue 9 Dec 2025, 11.28 h)
    is neither short nor on an evening or weekend.
  - The 3 alerts with the most Kendall/MIT gap bins are the 26-28 Jan 2026 storm days (Kendall recall 0.987-1.0).
    All 10 worst days have at least one alert; 26-29 Jan each have an alert live for 18-21 h.

## D20. Webpage (`docs/`) is generated from the result files — *first version built 2026-12-02; not published*
- `src/build_site.py` fills `src/site_template.html` from `results/*.json`, `results/test_days_main.csv`,
  `models/main/frozen.json` and the constants that define the label and slices. `tests/test_site.py` fails if the
  template text contains any digit outside a placeholder, so no number on the page is typed by hand. Sentences whose
  truth depends on the results ("weekend recall is lower", "all 10 lowest-recall days are weekends or holidays",
  "Kendall/MIT is close to the whole line", ...) are guarded by `claim(...)`; the build fails if one stops holding.
- **Display precision = stored precision.** Metrics are shown with 4 decimals and shares as percentages with 2
  decimals, exactly as stored, so every number can be found in `results/`. Reason: re-rounding a stored 4-decimal
  value to 3 decimals is wrong when it ends in 5. Example: test F1 is 0.5575017 (from the confusion counts); stored
  0.5575; Python's 3-decimal formatting printed 0.557, although 0.558 is correct. The build refuses ambiguous
  re-rounding, and precision, recall, F1, accuracy and base rates are recomputed from counts and checked against the
  stored values. The 3-decimal numbers elsewhere in this log were re-checked: the three whose stored value ends
  in 5 (D16 no-lag gradient boosting 0.364 and historical rate on the not-in-progress subset 0.218; D17 Kendall/MIT
  southbound rule 0.357) were recomputed from the stored test predictions (0.363517, 0.217543, 0.357499), so they
  are correctly rounded.
- New descriptive result for the page: `src/report_overview.py` writes `results/monthly_overview.json` and
  `results/figures/monthly_overview.png` (gap rate and mean planned departures per non-holiday weekday, by month).
  Its Sep 2025 value (7,449) differs from the ad-hoc 7,424 in D13 because holidays are excluded here; the page uses
  only `monthly_overview.json` (Jan 2024: 4,388; May 2025: 7,226).
- Kept off the page: the D9 claim that conditions before 2024 differed (no source yet); the MASSPIRG remark in D4.
  The page says instead that older data was not tested.
- **2026-12-04, sections added after a check against the HW4 brief.** The owner asked for the page to be checked
  against the assignment. Missing were: how the code handles errors and unexpected inputs (not on the page at all),
  an explicit "why machine learning" argument, the trade-offs between the two model families, and a conclusions
  section. The owner asked to see drafts first and approved them unchanged ("この文案で反映"). Added: "Why machine
  learning?" (end of The question), "Why gradient boosting rather than logistic regression" (Models), new sections
  "How the code handles errors and unexpected inputs" and "Conclusions" (before Limitations). The error section lists
  only behaviour that was checked in the code (`fetch` retries and 404 handling, Parquet magic-byte checks, `.part`
  files, schema and unknown-station errors, `weather_missing_rows` = 83 kept with native/median-plus-indicator
  handling, the `evaluate_test` overwrite guard, `metrics.py` checks, the page-build checks) and the unit tests that
  cover them. New `claim()` guards: gradient boosting > logistic regression on validation and test; the best no-lag
  model < the best rule; at least one window without weather. Small fixes: "PR-AUC (computed as average precision)",
  since `metrics.py` uses `average_precision_score`; source links now come from the URL constants of the download
  scripts (LAMP `index.csv`, GTFS archive pattern, alerts file); the license links to the PDF that
  https://www.mbta.com/developers links to. The GTFS archive folder (HTTP 403) and the Open-Meteo API endpoint (HTTP
  400 without parameters) cannot be opened in a browser, so they are shown as text or replaced by the docs page.
- Open items for the owner: repository URL and author line (`REPO_URL`, `AUTHOR` in `src/build_site.py`); whether to
  publish via GitHub Pages from `docs/`; whether to commit derived evaluation data (test predictions or the
  labelled dataset), which depends on the MassDOT license terms.

## D21. Publishing: repository, author line, committed evaluation data — *decided by the owner 2026-12-04*
- Repository name `HW4_red_line_service_gaps`, public. No author line on the page (`AUTHOR` stays unset). This
  Mac has no GitHub CLI or SSH key, so the owner creates the empty repository on github.com and runs `git push`
  (and signs in) themselves; the agent prepares the local repository and commits.
- **Evaluation data is committed** (owner's choice among: scripts and sample only / plus test predictions / plus
  test predictions and the full labelled dataset): `data/processed/dataset.parquet` (14 MB) and
  `data/processed/test_predictions_main.parquet` (24 MB). Reason: the brief asks for the evaluation data to be
  submitted, and the raw download is ~1.9 GB. Raw data stays out of the repository as before. Both files are
  derived from MBTA data (MassDOT Developers License Agreement) and contain Open-Meteo weather values (CC BY 4.0);
  the README states both. The agent did not read the full license text; a search summary says it grants limited,
  revocable rights to use, reproduce and redistribute the data under its terms.
- New `src/verify_test.py` recomputes every stored test metric from the committed predictions with the stored
  thresholds (16 methods, all fields identical on 2026-12-04). It loads no model, so it does not score the test set
  again; `tests/test_verify_test.py` runs it when the file is present.

## Engineering problems caught during the build (for the reflection)
- **Frozen thresholds were rounded** to 4 decimals, so test-time predictions near the cutoff would have differed from
  the validation-tuned model (historical baseline: TP 40,717 vs 40,980 on validation).
  Caught by dry-running the test evaluator on *validation* (`--dry-run-on-val`). Fixed; the dry run now reproduces
  every validation metric exactly.
- **Models pickled as `__main__.*`.** The baseline class and a transform function lived in the script run with
  `python -m`, so other scripts could not load the saved models. Moved them to `src/models.py`; a unit test guards this.
- **Leak test strength.** Deliberately injecting a future-information leak makes the truncation test fail, so the
  test is not vacuous.
- **A consistency check that could not see missing values (D18).** The check of LAMP headways against our own
  departure-time differences only compared rows where both existed. When LAMP stopped publishing the headway at
  Park Street southbound, the check still passed, and labels there silently became 0. It surfaced only in the
  per-station failure analysis, after the test run.
- **Double rounding on the webpage (D20).** The first page build showed test F1 as 0.557 instead of 0.558. Stored
  values were rounded twice. Caught by looking at the rendered page; fixed by showing stored precision and refusing
  ambiguous re-rounding.
- **Index alignment bug in the D18 helper.** It failed on inputs with a repeated index; the unit test caught this.
  It was fixed, and the results were regenerated byte-identical.

## Owner corrections/rejections
- **Analysis order: whole Red Line first, Kendall/MIT second** (owner, 2026-__-__). The initial plan was to study delay patterns at Kendall/MIT directly. The owner asked to reverse the order: build and evaluate the model on all Red Line stations first, then analyse Kendall/MIT. Reason: training on the whole line gives many more gap events to learn from and a reliable overall accuracy before narrowing down. As a result, training uses all 41 station-directions and Kendall/MIT is an evaluation slice only (D17).

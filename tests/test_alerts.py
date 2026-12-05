"""D19 alert matching: bin times, alert selection, time window with/without lead, station vs line scope."""

import numpy as np
import pandas as pd

from src.analyze_alerts import (OTHER_CAUSE, bin_window, cause_group, first_alert, match_bins,
                                select_disruptions)
from src.lamp_io import TZ


def ts(s: str) -> int:
    return int(pd.Timestamp(s, tz=TZ).timestamp())


def test_bin_window_follows_departure_convention_on_dst_day():
    # 2026-03-08: clocks jump 02:00 -> 03:00. A departure at 07:10 local is 6 h 10 min after midnight,
    # so src.departures gives dep_sec = 22200 -> bin 12. The bin window must contain that departure.
    dep = ts("2026-03-08 07:10")
    midnight = ts("2026-03-08 00:00")
    b = (dep - midnight) // 1800
    assert b == 12
    t0, t1 = bin_window(pd.Series([20260308]), pd.Series([b]))
    assert t0[0] <= dep < t1[0]
    assert t1[0] - t0[0] == 1800


def alert_rows(alert_id, versions, stops=(None,)):
    """versions: list of (last_modified, lifecycle, effect_detail, cause_detail); one row per version x stop."""
    rows = []
    for lm, life, eff, cause in versions:
        for s in stops:
            rows.append({"alert_id": alert_id, "effect_detail": eff, "cause_detail": cause, "lifecycle": life,
                         "header": f"alert {alert_id}", "created": versions[0][0], "last_modified": lm,
                         "closed": versions[-1][0], "route_id": "Red", "stop_id": s})
    return rows


def test_select_disruptions_rule():
    t = ts("2026-03-10 10:00")
    raw = pd.DataFrame(
        alert_rows(1, [(t, "NEW", "DELAY", "UNKNOWN_CAUSE"), (t + 1800, "NEW", "DELAY", "DISABLED_TRAIN")])
        + alert_rows(2, [(t, "UPCOMING", "SHUTTLE", "MAINTENANCE"), (t + 60, "ONGOING", "SHUTTLE", "MAINTENANCE")])
        + alert_rows(3, [(t, "NEW", "ESCALATOR_CLOSURE", "MAINTENANCE")], stops=("70061",))
        + alert_rows(4, [(t, "NEW", "DELAY", "SIGNAL_PROBLEM"), (t + 900, "NEW", "DELAY", "SIGNAL_PROBLEM")],
                     stops=("70061", "place-knncl", "999-not-red"))
        + alert_rows(5, [(t, "NEW", "DELAY", "POWER_PROBLEM"), (t + 60 * 3600, "NEW", "DELAY", "POWER_PROBLEM")])
        + alert_rows(6, [(t, "NEW", "NOTICE", "UNKNOWN_CAUSE"), (t + 600, "NEW", "SHUTTLE", "MEDICAL_EMERGENCY")]))
    stops = {"70061": "place-alfcl", "999-not-red": "place-xxxx"}
    kept, too_long = select_disruptions(raw, stops)
    assert kept.alert_id.tolist() == [1, 4, 6]
    assert too_long.alert_id.tolist() == [5]
    one = kept.set_index("alert_id")
    assert one.loc[1, "cause_group"] == "disabled train"          # latest version's cause
    assert one.loc[1, "created"] == t and one.loc[1, "closed"] == t + 1800
    assert bool(one.loc[1, "whole_line"]) and not bool(one.loc[4, "whole_line"])
    assert one.loc[4, "stations"] == ("place-alfcl", "place-knncl")  # non-Red stop dropped
    assert one.loc[6, "effect_detail"] == "SHUTTLE"


def test_match_bins_lead_and_scope():
    stations = ["place-alfcl", "place-knncl", "place-asmnl"]
    df = pd.DataFrame([(20260310, b, s) for b in (20, 21) for s in stations],
                      columns=["service_date", "bin", "parent_station"])
    df["row"] = np.arange(len(df))
    alerts = pd.DataFrame({
        "alert_id": [10, 11],
        "created": [ts("2026-03-10 10:40"), ts("2026-03-10 10:05")],
        "closed": [ts("2026-03-10 11:00"), ts("2026-03-10 10:20")],
        "whole_line": [True, False],
        "stations": [(), ("place-asmnl",)]})
    key = lambda p: sorted(zip(df.loc[p.row, "bin"], df.loc[p.row, "parent_station"], p.alert_id))

    strict = match_bins(df, alerts, lead_s=0, scope="station")
    assert key(strict) == sorted([(21, s, 10) for s in stations] + [(20, "place-asmnl", 11)])

    lead = match_bins(df, alerts, lead_s=1800, scope="station")
    assert key(lead) == sorted([(b, s, 10) for b in (20, 21) for s in stations] + [(20, "place-asmnl", 11)])

    line = match_bins(df, alerts, lead_s=0, scope="line")
    assert key(line) == sorted([(21, s, 10) for s in stations] + [(20, s, 11) for s in stations])


def test_first_alert_prefers_earliest_created():
    df = pd.DataFrame({"row": [0, 1, 2]})
    pairs = pd.DataFrame({"row": [0, 0, 1], "alert_id": [7, 5, 7], "created": [100, 200, 100]})
    out = first_alert(df, pairs)
    assert out.iloc[0] == 7 and out.iloc[1] == 7 and np.isnan(out.iloc[2])


def test_cause_group_unknown_code_goes_to_other():
    assert cause_group(pd.Series(["MEDICAL_EMERGENCY", "SOMETHING_NEW", None])).tolist() == [
        "medical emergency", OTHER_CAUSE, OTHER_CAUSE]

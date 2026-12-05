"""Label generation (DECISIONS.md D4, D11)."""

import pandas as pd

from conftest import hm, make_departures, make_planned
from src.dataset import bin_aggregates, flag_departures, label_bins

KN, OTHER = ("place-knncl", True), ("place-pktrm", False)


def build(actual, planned):
    pb = make_planned(planned)
    dep = flag_departures(make_departures(actual), pb)
    rows, stats = label_bins(pb, dep, bin_aggregates(dep))
    return rows.set_index(["parent_station", "direction_id", "bin"]).label, stats


def test_gap_rules_and_empty_bin(every):
    plan6 = every(hm(6, 0), hm(8, 0), 6)  # planned every 6 min, 06:00-08:00
    actual = [hm(6, 0), hm(6, 6), hm(6, 12), hm(6, 25),   # 13-min gap (2.17x, +7 min) ends in bin 12 -> 1
              hm(6, 36), hm(6, 42), hm(6, 48), hm(6, 54),  # 11-min gap is only 1.83x -> bin 13 = 0
              hm(7, 40)]                                   # 46-min gap: bin 14 has no train -> 1, bin 15 -> 1
    lab, stats = build({KN: actual, OTHER: every(hm(6, 0), hm(8, 0), 6)}, {KN: plan6, OTHER: plan6})
    assert lab[(*KN, 12)] == 1
    assert lab[(*KN, 13)] == 0
    assert lab[(*KN, 14)] == 1   # no departure, inside a flagged gap
    assert lab[(*KN, 15)] == 1
    assert (*KN, 16) not in lab.index  # after the last observed departure -> unobservable, excluded
    assert stats["bins_with_no_departure_kept"] == 1


def test_ratio_alone_is_not_enough():
    """Planned 4 min, actual gap 8.5 min: ratio 2.1 but only +4.5 min -> not a delay."""
    plan4 = [hm(7, 0) + 240 * i for i in range(8)]
    actual = [hm(7, 0), hm(7, 4), hm(7, 12, 30), hm(7, 16, 30), hm(7, 20, 30)]
    lab, _ = build({KN: actual, OTHER: plan4}, {KN: plan4, OTHER: plan4})
    assert lab[(*KN, 14)] == 0


def test_line_wide_outage_and_closed_station_are_excluded(every):
    plan = every(hm(6, 0), hm(8, 0), 6)
    actual_kn = [t for t in plan if not hm(7, 0) <= t < hm(7, 30)]   # no trains anywhere 07:00-07:30
    actual_other = [t for t in plan if not hm(7, 0) <= t < hm(7, 30)]
    closed = ("place-harsq", True)                                    # planned but never observed that day
    lab, stats = build({KN: actual_kn, OTHER: actual_other}, {KN: plan, OTHER: plan, closed: plan})
    assert (*KN, 14) not in lab.index
    assert not any(i[0] == "place-harsq" for i in lab.index)
    assert stats["excluded_line_wide_no_departures"] >= 2
    assert stats["excluded_no_departures_that_day"] == len(make_planned({closed: plan}))

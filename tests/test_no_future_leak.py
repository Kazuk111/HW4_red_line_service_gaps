"""Lag features at bin start t must not change when every departure at or after t is deleted."""

import numpy as np
import pandas as pd

from conftest import hm, make_departures, make_planned
from src.dataset import LAG_FEATURES, SD, bin_aggregates, flag_departures, lag_features


def features(actual: pd.DataFrame, pb: pd.DataFrame) -> pd.DataFrame:
    dep = flag_departures(actual, pb)
    rows = pb[SD + ["bin", "planned_hw_s"]]
    return lag_features(rows, dep, bin_aggregates(dep), pb).set_index(SD + ["bin"])[LAG_FEATURES].sort_index()


def test_truncating_the_future_does_not_change_lag_features():
    rng = np.random.default_rng(0)
    stations = [("place-knncl", True), ("place-knncl", False), ("place-pktrm", True)]
    plan = {s: [hm(5, 30) + 360 * i for i in range(40)] for s in stations}
    actual = {s: sorted(set(np.round(hm(5, 30) + np.cumsum(rng.exponential(420, 38)), 0))) for s in stations}
    pb = make_planned(plan)
    full_dep = make_departures(actual)
    full = features(full_dep, pb)
    for b in sorted(pb.bin.unique()):
        t = b * 1800
        trunc = features(full_dep[full_dep.dep_sec < t], pb)
        a = full.xs(b, level="bin")
        c = trunc.xs(b, level="bin")
        pd.testing.assert_frame_equal(a, c, check_dtype=False, obj=f"lag features at bin {b}")


def test_label_columns_are_not_features():
    from src.train import FEATURE_SETS, FORBIDDEN
    for cols in FEATURE_SETS.values():
        assert not FORBIDDEN & set(cols)

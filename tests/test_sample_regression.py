"""Recompute labels and lag features for the committed one-day sample and compare with the stored output."""

from pathlib import Path

import pandas as pd
import pytest

from src.dataset import LAG_FEATURES, SD, bin_aggregates, flag_departures, label_bins, lag_features

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
FILES = sorted(SAMPLE.glob("dataset_*.csv"))


@pytest.mark.skipif(not FILES, reason="no committed sample (run python -m src.make_sample)")
def test_sample_labels_and_lags_reproduce():
    d = FILES[0].stem.split("_")[-1]
    dep = pd.read_csv(SAMPLE / f"red_departures_{d}.csv")
    pb = pd.read_csv(SAMPLE / f"planned_bins_{d}.csv")
    want = pd.read_csv(FILES[0]).set_index(SD + ["bin"]).sort_index()
    fdep = flag_departures(dep, pb)
    agg = bin_aggregates(fdep)
    rows, _ = label_bins(pb, fdep, agg)
    got = lag_features(rows, fdep, agg, pb).set_index(SD + ["bin"]).sort_index()
    assert got.index.equals(want.index)
    assert (got.label == want.label).all()
    pd.testing.assert_frame_equal(got[LAG_FEATURES], want[LAG_FEATURES], check_dtype=False)

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.schedule import planned_bins  # noqa: E402

DAY = 20250203  # a Monday


def hm(h: int, m: int, s: int = 0) -> float:
    return float(h * 3600 + m * 60 + s)


def make_departures(times: dict) -> pd.DataFrame:
    """times: {(station, direction): [dep_sec, ...]} -> departures frame with LAMP-style headways."""
    rows = []
    for (st, d), ts in times.items():
        ts = sorted(ts)
        for i, t in enumerate(ts):
            rows.append({"service_date": DAY, "parent_station": st, "direction_id": d, "dep_sec": t,
                         "headway_s": np.nan if i == 0 else t - ts[i - 1], "trip_id": f"t{i}", "is_added_trip": False})
    return pd.DataFrame(rows)


def make_planned(times: dict) -> pd.DataFrame:
    rows = [{"service_date": DAY, "parent_station": st, "direction_id": d, "dep_sec": t}
            for (st, d), ts in times.items() for t in ts]
    return planned_bins(pd.DataFrame(rows))


@pytest.fixture
def every(request=None):
    def _every(start: float, end: float, step_min: float) -> list[float]:
        return list(np.arange(start, end + 1, step_min * 60))
    return _every

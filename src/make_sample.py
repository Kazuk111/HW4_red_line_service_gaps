"""Write a small, committed sample (one training-period service day) to data/sample/.

Files:
  red_departures_<date>.csv  actual departures (input to labelling)
  planned_bins_<date>.csv    planned schedule bins (input to labelling)
  dataset_<date>.csv         the resulting labelled feature rows
tests/test_sample_regression.py recomputes labels and lag features from the first two files and checks
they equal the third, so readers can verify the label logic without downloading the full data.

Usage:
    python -m src.make_sample --date 20250204
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, SAMPLE = ROOT / "data" / "processed", ROOT / "data" / "sample"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", type=int, default=20250204)
    a = ap.parse_args()
    d = a.date
    ds = pd.read_parquet(PROC / "dataset.parquet", filters=[("service_date", "==", d)])
    if ds.empty or (ds.split != "train").any():
        raise ValueError(f"{d} must be a training-period date present in the dataset")
    SAMPLE.mkdir(parents=True, exist_ok=True)
    pd.read_parquet(PROC / "red_departures.parquet", filters=[("service_date", "==", d)]) \
        .to_csv(SAMPLE / f"red_departures_{d}.csv", index=False)
    pd.read_parquet(PROC / "planned_bins.parquet", filters=[("service_date", "==", d)]) \
        .to_csv(SAMPLE / f"planned_bins_{d}.csv", index=False)
    ds.to_csv(SAMPLE / f"dataset_{d}.csv", index=False)
    print(f"wrote sample for {d}: {len(ds)} labelled rows, positive rate {ds.label.mean():.3f}")


if __name__ == "__main__":
    main()

"""Objects that are pickled with trained models. Kept in an importable module (not in a script run as __main__)
so that saved models can be loaded by other scripts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def log1p_clip(x):
    """log(1 + max(x, 0)), used for skewed non-negative features in the logistic regression."""
    return np.log1p(np.clip(x, 0, None))


def gap_in_progress(df: pd.DataFrame, ratio_k: float = 2.0, excess_s: float = 300) -> np.ndarray:
    """Non-AI rule: 1 if, at the bin start, the time since the last departure already meets the label thresholds.

    In that case the label is (almost) certainly 1, so this rule shows how much is "already happening".
    """
    since = df.since_last_dep_min * 60
    hit = (since >= ratio_k * df.planned_hw_s) & (since - df.planned_hw_s >= excess_s)
    return hit.fillna(False).to_numpy().astype(int)


def since_last_score(df: pd.DataFrame) -> np.ndarray:
    """Non-AI rule score: minutes since the last departure / planned headway (threshold chosen on validation)."""
    return df.since_last_ratio.fillna(0).to_numpy()


class HistoricalRate:
    """Non-AI baseline: training-set delay rate by time-of-day bin x day of week (line is constant: Red)."""

    def fit(self, df: pd.DataFrame) -> "HistoricalRate":
        self.table = df.groupby(["bin", "dow"]).label.mean()
        self.default = float(df.label.mean())
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_frame(df[["bin", "dow"]])
        return self.table.reindex(idx).fillna(self.default).to_numpy()

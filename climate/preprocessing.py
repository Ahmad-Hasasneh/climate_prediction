"""Scaling fitted on training rows only, and sliding-window construction."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scaler:
    """Per-column affine scaling: scaled = (value - center) / scale."""

    center: np.ndarray
    scale: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.center) / self.scale

    def inverse(self, scaled: np.ndarray) -> np.ndarray:
        return scaled * self.scale + self.center


def fit_scaler(train: pd.DataFrame, robust: tuple[str, ...] = ("wind_speed",)) -> Scaler:
    """Fit a scaler on the training rows.

    Columns are min-max scaled to [0, 1]. Columns listed in `robust` are
    scaled by median and interquartile range instead, because they have
    outliers. These are the choices the 2024 notebook made.
    """
    center = train.min()
    scale = train.max() - center
    for column in robust:
        q1, median, q3 = train[column].quantile([0.25, 0.5, 0.75])
        center[column], scale[column] = median, q3 - q1
    return Scaler(center.to_numpy(), scale.to_numpy())


def day_of_year_features(dates: pd.DatetimeIndex) -> np.ndarray:
    """Position in the year as (sine, cosine), so 31 December sits next to 1 January."""
    angle = 2 * np.pi * dates.day_of_year.to_numpy() / 365.25
    return np.column_stack([np.sin(angle), np.cos(angle)])


def make_windows(
    features: np.ndarray,
    target: np.ndarray,
    window: int,
    start: int,
    stop: int,
    use_history: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build model inputs for the target rows in [start, stop).

    Each input is the `window` rows just before its target row, so it never
    contains the target day or anything after it. With `use_history` the
    first targets of the range take their input from rows before `start`;
    without it they are skipped, which is what the 2024 notebook did.

    Returns (inputs, targets, target_rows) with shapes
    (n, window, n_features), (n,) and (n,).
    """
    first = max(window, start if use_history else start + window)
    rows = np.arange(first, stop)
    inputs = np.stack([features[row - window : row] for row in rows])
    return inputs, target[rows], rows

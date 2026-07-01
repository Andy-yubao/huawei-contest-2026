"""Shared pure-NumPy history imputation for training and submission inference."""

from __future__ import annotations

from datetime import datetime

import numpy as np


HISTORY_HOURS = 336
KPI_COUNT = 4


def _hour_of_day(value):
    if isinstance(value, datetime):
        return value.hour
    if isinstance(value, np.datetime64):
        return int(value.astype('datetime64[h]').astype(np.int64) % 24)
    text = str(value).strip()
    return int(text.split(' ')[1].split(':')[0])


def fill_history_nil(kpi_history, times):
    """Fill one [336,4] history without accessing data outside the sample.

    Behavior matches the legacy submission inference: forward fill each KPI,
    backward fill leading gaps, then use an in-sample same-clock-hour mean for
    anything still missing. If a KPI is entirely NIL, the fallback is zero.
    """
    history = np.asarray(kpi_history, dtype=np.float64)
    if history.shape != (HISTORY_HOURS, KPI_COUNT):
        raise ValueError(
            f'expected history shape {(HISTORY_HOURS, KPI_COUNT)}, got {history.shape}'
        )
    if len(times) != HISTORY_HOURS:
        raise ValueError(f'expected {HISTORY_HOURS} timestamps, got {len(times)}')

    filled = history.copy()

    row_indices = np.arange(HISTORY_HOURS)
    for column in range(KPI_COUNT):
        valid = np.isfinite(filled[:, column])
        if not valid.any():
            continue
        first_valid = int(np.flatnonzero(valid)[0])
        source_indices = np.where(valid, row_indices, 0)
        np.maximum.accumulate(source_indices, out=source_indices)
        filled[:, column] = filled[source_indices, column]
        # Forward fill leaves only the leading gap; backward fill makes every
        # leading position equal to the first observed value.
        filled[:first_valid, column] = history[first_valid, column]

    hours = np.asarray([_hour_of_day(value) for value in times], dtype=np.int64)
    hour_sums = np.zeros((24, KPI_COUNT), dtype=np.float64)
    hour_counts = np.zeros((24, KPI_COUNT), dtype=np.int64)
    for index, hour in enumerate(hours):
        valid = np.isfinite(filled[index])
        hour_sums[hour, valid] += filled[index, valid]
        hour_counts[hour, valid] += 1

    hour_means = np.zeros((24, KPI_COUNT), dtype=np.float64)
    np.divide(hour_sums, hour_counts, out=hour_means, where=hour_counts > 0)
    for index, hour in enumerate(hours):
        missing = ~np.isfinite(filled[index])
        filled[index, missing] = hour_means[hour, missing]

    return filled

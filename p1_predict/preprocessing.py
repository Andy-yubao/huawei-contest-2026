"""Canonical, leakage-safe preprocessing for Problem 1.

Key guarantees:
- Official CSV files are never modified.
- Timestamps are parsed as datetimes, never sorted as strings.
- Missing train hours are inserted explicitly as all-NaN rows.
- Test samples retain the official independent 336-row block boundaries.
- Raw targets and observation masks are preserved for masked loss/evaluation.
- History imputation uses only the sample's own 336 known hours and is shared
  by training and inference.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "线上阶段数据集", "AI数据集")
TRAIN_PATH = os.path.join(DATA_DIR, "train_data.csv")
TEST_PATH = os.path.join(DATA_DIR, "test_data.csv")
WEATHER_PATH = os.path.join(DATA_DIR, "weather.csv")


@dataclass
class CellSeries:
    cell: str
    times: np.ndarray          # datetime64[h], shape [T]
    values: np.ndarray         # float64, shape [T, 4], raw NaN retained
    observed: np.ndarray       # bool, shape [T, 4]
    inserted_hours: np.ndarray # bool, shape [T]


@dataclass
class ForecastSample:
    cell: str
    history_times: np.ndarray
    history_raw: np.ndarray
    history_filled: np.ndarray
    history_observed: np.ndarray
    valid_count_by_hour: np.ndarray  # [24, 4]
    target_time: np.datetime64 | None = None
    target_raw: np.ndarray | None = None
    target_observed: np.ndarray | None = None


def parse_timestamp(value: str) -> datetime:
    return datetime.strptime(value.strip(), "%Y/%m/%d %H:%M")


def parse_kpi(value: str) -> float:
    text = value.strip()
    if not text or text.upper() == "NIL":
        return np.nan
    try:
        number = float(text)
    except ValueError:
        return np.nan
    return number if np.isfinite(number) and number >= 0 else np.nan


def _merge_duplicate_rows(rows: Iterable[np.ndarray]) -> np.ndarray:
    """Merge duplicates column-wise, preferring the first finite observation."""
    merged = np.full(4, np.nan, dtype=np.float64)
    for row in rows:
        take = ~np.isfinite(merged) & np.isfinite(row)
        merged[take] = row[take]
    return merged


def load_train_series(path: str = TRAIN_PATH) -> tuple[dict[str, CellSeries], dict]:
    grouped: dict[str, dict[datetime, list[np.ndarray]]] = {}
    malformed_rows = 0
    duplicate_rows = 0

    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            if len(row) < 6:
                malformed_rows += 1
                continue
            try:
                timestamp = parse_timestamp(row[0])
            except ValueError:
                malformed_rows += 1
                continue
            cell = row[1].strip()
            values = np.asarray([parse_kpi(v) for v in row[2:6]], dtype=np.float64)
            cell_rows = grouped.setdefault(cell, {})
            if timestamp in cell_rows:
                duplicate_rows += 1
            cell_rows.setdefault(timestamp, []).append(values)

    result = {}
    inserted_total = 0
    for cell, by_time in grouped.items():
        start = min(by_time)
        end = max(by_time)
        length = int((end - start).total_seconds() // 3600) + 1
        times = np.asarray(
            [np.datetime64(start + timedelta(hours=i), "h") for i in range(length)]
        )
        values = np.full((length, 4), np.nan, dtype=np.float64)
        inserted = np.ones(length, dtype=bool)
        for timestamp, rows in by_time.items():
            offset = int((timestamp - start).total_seconds() // 3600)
            values[offset] = _merge_duplicate_rows(rows)
            inserted[offset] = False
        inserted_total += int(inserted.sum())
        result[cell] = CellSeries(
            cell=cell,
            times=times,
            values=values,
            observed=np.isfinite(values),
            inserted_hours=inserted,
        )

    report = {
        "cells": len(result),
        "malformed_rows": malformed_rows,
        "duplicate_rows": duplicate_rows,
        "inserted_hours": inserted_total,
    }
    return result, report


def impute_history(values: np.ndarray, times: np.ndarray):
    """Fill one history window using no data outside that 336-hour window.

    Order:
    1. Per-cell, same-clock-hour median.
    2. Per-cell, same-clock-hour mean (normally only a numerical fallback).
    3. Linear interpolation between known history values, with edge extension.
    4. Per-KPI sample median, then zero only if the entire KPI is absent.

    Returns filled values, original observation mask, and [24,4] valid counts.
    """
    raw = np.asarray(values, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 4:
        raise ValueError(f"expected [T,4], got {raw.shape}")
    if len(times) != len(raw):
        raise ValueError("times and values have different lengths")

    observed = np.isfinite(raw)
    filled = raw.copy()
    hours = np.asarray(times).astype("datetime64[h]").astype(np.int64) % 24
    valid_count = np.zeros((24, 4), dtype=np.int64)

    for hour in range(24):
        positions = hours == hour
        if not positions.any():
            continue
        for kpi in range(4):
            valid = raw[positions, kpi]
            valid = valid[np.isfinite(valid)]
            valid_count[hour, kpi] = len(valid)
            missing_positions = positions & ~np.isfinite(filled[:, kpi])
            if len(valid) and missing_positions.any():
                filled[missing_positions, kpi] = np.median(valid)
            # Explicit mean fallback for compatibility with the documented
            # policy; it matters only if median computation was non-finite.
            missing_positions = positions & ~np.isfinite(filled[:, kpi])
            if len(valid) and missing_positions.any():
                filled[missing_positions, kpi] = np.mean(valid)

    x = np.arange(len(filled))
    for kpi in range(4):
        valid = np.isfinite(filled[:, kpi])
        if valid.any() and not valid.all():
            filled[:, kpi] = np.interp(x, x[valid], filled[valid, kpi])
        if not np.isfinite(filled[:, kpi]).all():
            finite_raw = raw[np.isfinite(raw[:, kpi]), kpi]
            fallback = float(np.median(finite_raw)) if len(finite_raw) else 0.0
            filled[~np.isfinite(filled[:, kpi]), kpi] = fallback

    return filled, observed, valid_count


def build_train_samples(
    series: dict[str, CellSeries], input_len: int = 336,
    output_len: int = 24, stride: int = 24,
) -> list[ForecastSample]:
    samples = []
    for cell_data in series.values():
        total = len(cell_data.times)
        for start in range(0, total - input_len - output_len + 1, stride):
            history_end = start + input_len
            target_end = history_end + output_len
            history_raw = cell_data.values[start:history_end].copy()
            history_times = cell_data.times[start:history_end].copy()
            filled, observed, valid_count = impute_history(history_raw, history_times)
            target_raw = cell_data.values[history_end:target_end].copy()
            samples.append(ForecastSample(
                cell=cell_data.cell,
                history_times=history_times,
                history_raw=history_raw,
                history_filled=filled,
                history_observed=observed,
                valid_count_by_hour=valid_count,
                target_time=cell_data.times[history_end],
                target_raw=target_raw,
                target_observed=np.isfinite(target_raw),
            ))
    samples.sort(key=lambda sample: (sample.target_time, sample.cell))
    return samples


def load_test_samples(path: str = TEST_PATH, chunk_size: int = 336):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            if len(row) < 6:
                continue
            rows.append((
                row[1].strip(), np.datetime64(parse_timestamp(row[0]), "h"),
                np.asarray([parse_kpi(v) for v in row[2:6]], dtype=np.float64),
            ))

    if len(rows) % chunk_size:
        raise ValueError(f"test rows {len(rows)} not divisible by {chunk_size}")

    samples = []
    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        cells = {row[0] for row in chunk}
        if len(cells) != 1:
            raise ValueError(f"mixed cells in test chunk {start // chunk_size}")
        times = np.asarray([row[1] for row in chunk])
        if not np.all(np.diff(times).astype("timedelta64[h]") == np.timedelta64(1, "h")):
            raise ValueError(f"non-contiguous test chunk {start // chunk_size}")
        raw = np.asarray([row[2] for row in chunk])
        filled, observed, valid_count = impute_history(raw, times)
        samples.append(ForecastSample(
            cell=chunk[0][0],
            history_times=times,
            history_raw=raw,
            history_filled=filled,
            history_observed=observed,
            valid_count_by_hour=valid_count,
        ))
    return samples


def split_by_date(samples: list[ForecastSample], boundary="2024-08-15"):
    boundary_time = np.datetime64(boundary, "h")
    train = [sample for sample in samples if sample.target_time < boundary_time]
    validation = [sample for sample in samples if sample.target_time >= boundary_time]
    return train, validation


def load_weather_clean(path: str = WEATHER_PATH):
    """Load weather and repair only unambiguous isolated year typos.

    A date is repaired when its year differs from the dominant year, replacing
    that year creates a missing date exactly adjacent to the dominant range,
    and the candidate date does not already exist.
    """
    raw_rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        for row in reader:
            if row:
                raw_rows.append(row)

    parsed = [datetime.strptime(row[0].strip(), "%Y%m%d").date() for row in raw_rows]
    years, counts = np.unique([day.year for day in parsed], return_counts=True)
    dominant_year = int(years[np.argmax(counts)])
    existing = set(parsed)
    repairs = []
    result = {}
    dominant_dates = [day for day in parsed if day.year == dominant_year]
    dominant_min, dominant_max = min(dominant_dates), max(dominant_dates)

    for row, day in zip(raw_rows, parsed):
        repaired = day
        if day.year != dominant_year:
            candidate = day.replace(year=dominant_year)
            adjacent = candidate in {
                dominant_min - timedelta(days=1), dominant_max + timedelta(days=1)
            }
            if candidate not in existing and adjacent:
                repaired = candidate
                repairs.append((day.isoformat(), candidate.isoformat()))
        result[repaired.strftime("%Y%m%d")] = row[1:]

    return result, {"header": header, "repairs": repairs, "dominant_year": dominant_year}

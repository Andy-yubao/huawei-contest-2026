"""Audit Problem 1 data ordering, validation splits, and seasonal baselines.

This script intentionally reads the raw CSV instead of reusing the training
pipeline, so it can detect errors in that pipeline.  It does not train or
overwrite model artifacts.

Run from the repository root:
    python p1_predict/audit_validation.py
"""

from __future__ import annotations

import csv
import os
import warnings
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "线上阶段数据集", "AI数据集")
TRAIN_PATH = os.path.join(DATA_DIR, "train_data.csv")
TEST_PATH = os.path.join(DATA_DIR, "test_data.csv")
PARAMETER_PATH = os.path.join(DATA_DIR, "parameter.csv")
DATE_BOUNDARY = datetime(2024, 8, 15)


def parse_time(value: str) -> datetime:
    return datetime.strptime(value.strip(), "%Y/%m/%d %H:%M")


def parse_kpi(value: str) -> float:
    value = value.strip()
    if not value or value == "NIL":
        return np.nan
    try:
        parsed = float(value)
    except ValueError:
        return np.nan
    return parsed if parsed >= 0 else np.nan


def load_raw_train() -> dict[str, list[tuple[datetime, np.ndarray]]]:
    groups: dict[str, list[tuple[datetime, np.ndarray]]] = defaultdict(list)
    with open(TRAIN_PATH, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            if len(row) < 6:
                continue
            groups[row[1].strip()].append(
                (parse_time(row[0]), np.array([parse_kpi(x) for x in row[2:6]]))
            )

    for cell, records in groups.items():
        records.sort(key=lambda item: item[0])
        deduped = []
        seen = set()
        for record in records:
            if record[0] not in seen:
                deduped.append(record)
                seen.add(record[0])
        groups[cell] = deduped
    return dict(groups)


def build_windows(groups, input_len=336, output_len=24, stride=24):
    histories, targets, pred_times, cells = [], [], [], []
    non_contiguous = 0
    expected_step = np.timedelta64(1, "h")

    for cell, records in groups.items():
        times = np.array([np.datetime64(t) for t, _ in records])
        values = np.array([v for _, v in records], dtype=np.float64)
        for start in range(0, len(records) - input_len - output_len + 1, stride):
            end = start + input_len + output_len
            if not np.all(np.diff(times[start:end]) == expected_step):
                non_contiguous += 1
            histories.append(values[start : start + input_len])
            targets.append(values[start + input_len : end])
            pred_times.append(times[start + input_len])
            cells.append(cell)

    return (
        np.asarray(histories),
        np.asarray(targets),
        np.asarray(pred_times),
        np.asarray(cells),
        non_contiguous,
    )


def seasonal_median_predict(histories: np.ndarray) -> np.ndarray:
    shaped = histories.reshape(-1, 14, 24, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        prediction = np.nanmedian(shaped, axis=1)
        fallback = np.nanmedian(shaped, axis=(1, 2))
    prediction = np.where(np.isnan(prediction), fallback[:, None, :], prediction)
    return np.nan_to_num(prediction, nan=0.0)


def mapeauc(y_true: np.ndarray, y_pred: np.ndarray):
    true = y_true.reshape(-1, 4)
    pred = y_pred.reshape(-1, 4)
    valid_nil = np.isfinite(true).all(axis=1)
    thresholds = np.percentile(true[valid_nil], 5, axis=0)
    valid = valid_nil & (true >= thresholds).all(axis=1)
    hour_mape = np.mean(np.abs(pred[valid] - true[valid]) / true[valid], axis=1)
    ratios = np.array([np.mean(hour_mape < t) for t in (0.2, 0.3, 0.4, 0.5)])
    return {
        "mapeauc": float(ratios.mean()),
        "ratios": ratios,
        "thresholds": thresholds,
        "hours_before_filter": int(len(true)),
        "hours_after_nil": int(valid_nil.sum()),
        "hours_final": int(valid.sum()),
    }


def load_test_cells() -> set[str]:
    cells = set()
    with open(TEST_PATH, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            if len(row) >= 2:
                cells.add(row[1].strip())
    return cells


def load_sites():
    sites = {}
    with open(PARAMETER_PATH, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            if len(row) >= 5:
                sites[row[0].strip()] = (row[3].strip(), row[4].strip())
    return sites


def print_result(name, result):
    ratios = ", ".join(f"{x:.4f}" for x in result["ratios"])
    print(f"{name}: MAPEAUC={result['mapeauc']:.4f}, R=[{ratios}], "
          f"hours={result['hours_final']}/{result['hours_before_filter']}")


def main():
    groups = load_raw_train()
    histories, targets, pred_times, cells, skipped = build_windows(groups)
    order = np.argsort(pred_times, kind="stable")
    histories, targets = histories[order], targets[order]
    pred_times, cells = pred_times[order], cells[order]

    print("=== Raw-data audit ===")
    print(f"train_cells={len(groups)} samples={len(histories)} skipped_non_contiguous={skipped}")
    print(f"prediction_dates={pred_times.min()} .. {pred_times.max()}")

    split_idx = int(len(histories) * 0.8)
    sample_val = np.arange(len(histories)) >= split_idx
    print(f"sample_80_20: split_idx={split_idx}, "
          f"last_train={pred_times[split_idx - 1]}, first_val={pred_times[split_idx]}")
    boundary_day = np.datetime64(DATE_BOUNDARY)
    split_day = pred_times[split_idx].astype("datetime64[D]")
    counts = Counter(cells[pred_times.astype("datetime64[D]") == split_day])
    del counts  # Cell identity is irrelevant; report sample counts below.
    day_mask = pred_times.astype("datetime64[D]") == split_day
    print(f"split_day={split_day}: train_samples={int((day_mask & ~sample_val).sum())}, "
          f"val_samples={int((day_mask & sample_val).sum())}")

    predictions = seasonal_median_predict(histories)
    print_result("seasonal_median/sample_80_20", mapeauc(targets[sample_val], predictions[sample_val]))

    date_val = pred_times >= boundary_day
    print(f"date_boundary: train={int((~date_val).sum())}, val={int(date_val.sum())}, "
          f"first_val={pred_times[date_val].min()}")
    print_result("seasonal_median/date_boundary", mapeauc(targets[date_val], predictions[date_val]))

    train_cells = set(groups)
    test_cells = load_test_cells()
    print(f"cell_overlap: train={len(train_cells)} test={len(test_cells)} "
          f"intersection={len(train_cells & test_cells)}")

    sites = load_sites()
    train_sites = {sites[c] for c in train_cells if c in sites}
    test_with_train_site = sum(c in sites and sites[c] in train_sites for c in test_cells)
    print(f"test_cells_sharing_train_site={test_with_train_site}/{len(test_cells)}")


if __name__ == "__main__":
    main()

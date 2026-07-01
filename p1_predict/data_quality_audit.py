"""Read-only quality audit for the official Problem 1 CSV files.

The audit never rewrites source data. It reports timestamp corruption,
duplicates, missing hours, malformed KPI values, NIL patterns, test chunk
integrity, and metadata coverage.

Run from repository root:
    python p1_predict/data_quality_audit.py
"""

from __future__ import annotations

import csv
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "线上阶段数据集", "AI数据集")
TRAIN_PATH = os.path.join(DATA_DIR, "train_data.csv")
TEST_PATH = os.path.join(DATA_DIR, "test_data.csv")
PARAMETER_PATH = os.path.join(DATA_DIR, "parameter.csv")
WEATHER_PATH = os.path.join(DATA_DIR, "weather.csv")


def parse_time(value: str):
    try:
        return datetime.strptime(value.strip(), "%Y/%m/%d %H:%M")
    except ValueError:
        return None


def classify_kpi(value: str):
    text = value.strip()
    if not text or text.upper() == "NIL":
        return np.nan, "nil"
    try:
        number = float(text)
    except ValueError:
        return np.nan, "nonnumeric"
    if not math.isfinite(number):
        return np.nan, "nonfinite"
    if number < 0:
        return np.nan, "negative"
    return number, "valid"


def scan_series_csv(path: str, is_test: bool):
    groups = defaultdict(list)
    field_counts = Counter()
    value_status = Counter()
    nil_pattern = Counter()
    raw_rows = [] if is_test else None

    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        for line_no, row in enumerate(reader, 2):
            field_counts[len(row)] += 1
            if len(row) < 6:
                continue
            timestamp = parse_time(row[0])
            cell = row[1].strip()
            values, statuses = zip(*(classify_kpi(v) for v in row[2:6]))
            value_status.update(statuses)
            nil_pattern[sum(s != "valid" for s in statuses)] += 1
            item = (timestamp, np.asarray(values, dtype=np.float64), line_no, row[0].strip())
            groups[cell].append(item)
            if is_test:
                raw_rows.append((cell, *item))

    return {
        "header": header,
        "groups": dict(groups),
        "field_counts": field_counts,
        "value_status": value_status,
        "nil_pattern": nil_pattern,
        "raw_rows": raw_rows,
    }


def summarize_groups(groups):
    lengths = []
    spans = []
    missing_hours = 0
    duplicate_rows = 0
    duplicate_conflicts = 0
    parse_errors = 0
    raw_order_violations = 0
    non_hour_timestamps = 0
    gap_sizes = Counter()
    cells_with_gap = []
    global_min = None
    global_max = None

    for cell, records in groups.items():
        lengths.append(len(records))
        parsed = []
        previous = None
        for timestamp, values, line_no, raw_time in records:
            del line_no, raw_time
            if timestamp is None:
                parse_errors += 1
                continue
            if timestamp.minute != 0 or timestamp.second != 0:
                non_hour_timestamps += 1
            if previous is not None and timestamp <= previous:
                raw_order_violations += 1
            previous = timestamp
            parsed.append((timestamp, values))

        by_time = defaultdict(list)
        for timestamp, values in parsed:
            by_time[timestamp].append(values)
        duplicate_rows += sum(len(rows) - 1 for rows in by_time.values())
        for rows in by_time.values():
            if len(rows) > 1:
                stack = np.asarray(rows)
                for column in range(4):
                    finite = stack[np.isfinite(stack[:, column]), column]
                    if len(finite) > 1 and not np.allclose(finite, finite[0]):
                        duplicate_conflicts += 1

        times = sorted(by_time)
        if not times:
            continue
        global_min = times[0] if global_min is None else min(global_min, times[0])
        global_max = times[-1] if global_max is None else max(global_max, times[-1])
        span = int((times[-1] - times[0]).total_seconds() // 3600) + 1
        spans.append(span)
        missing_hours += max(0, span - len(times))
        cell_gaps = []
        for left, right in zip(times, times[1:]):
            delta = int((right - left).total_seconds() // 3600)
            if delta != 1:
                gap_sizes[delta] += 1
                cell_gaps.append((left, right, delta))
        if cell_gaps:
            cells_with_gap.append((cell, cell_gaps))

    return {
        "cells": len(groups),
        "lengths": np.asarray(lengths),
        "spans": np.asarray(spans),
        "global_min": global_min,
        "global_max": global_max,
        "missing_hours": missing_hours,
        "duplicate_rows": duplicate_rows,
        "duplicate_conflicts": duplicate_conflicts,
        "parse_errors": parse_errors,
        "raw_order_violations": raw_order_violations,
        "non_hour_timestamps": non_hour_timestamps,
        "gap_sizes": gap_sizes,
        "cells_with_gap": cells_with_gap,
    }


def summarize_test_chunks(raw_rows):
    chunk_size = 336
    issues = []
    predicted_starts = Counter()
    for start in range(0, len(raw_rows), chunk_size):
        chunk = raw_rows[start : start + chunk_size]
        if len(chunk) != chunk_size:
            issues.append((start // chunk_size, "partial", len(chunk)))
            continue
        cells = {row[0] for row in chunk}
        times = [row[1] for row in chunk]
        if len(cells) != 1:
            issues.append((start // chunk_size, "mixed_cells", sorted(cells)))
        if any(t is None for t in times):
            issues.append((start // chunk_size, "bad_timestamp", None))
            continue
        bad_steps = sum(right - left != timedelta(hours=1) for left, right in zip(times, times[1:]))
        if bad_steps:
            issues.append((start // chunk_size, "non_contiguous", bad_steps))
        predicted_starts[times[-1] + timedelta(hours=1)] += 1
    return issues, predicted_starts


def scan_parameter():
    rows = {}
    duplicates = 0
    invalid_numeric = Counter()
    sites = defaultdict(list)
    with open(PARAMETER_PATH, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for row in reader:
            if len(row) < 5:
                continue
            cell = row[0].strip()
            if cell in rows:
                duplicates += 1
            parsed = []
            for name, value in zip(("azimuth", "x", "y"), (row[1], row[3], row[4])):
                try:
                    parsed.append(float(value))
                except ValueError:
                    invalid_numeric[name] += 1
                    parsed.append(np.nan)
            rows[cell] = (parsed[0], row[2].strip(), parsed[1], parsed[2])
            if np.isfinite(parsed[1]) and np.isfinite(parsed[2]):
                sites[(parsed[1], parsed[2])].append(cell)
    return rows, duplicates, invalid_numeric, sites


def scan_weather():
    dates = Counter()
    bad_dates = 0
    missing_tokens = Counter()
    with open(WEATHER_PATH, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        for row in reader:
            if not row:
                continue
            try:
                day = datetime.strptime(row[0].strip(), "%Y%m%d").date()
                dates[day] += 1
            except ValueError:
                bad_dates += 1
            for index, value in enumerate(row[2:], 2):
                if value.strip() in {"", "/", "NIL"}:
                    missing_tokens[header[index]] += 1
    return dates, bad_dates, missing_tokens


def describe_int(values):
    if len(values) == 0:
        return "empty"
    unique, counts = np.unique(values, return_counts=True)
    return f"min={values.min()} median={np.median(values):.0f} max={values.max()} distribution={dict(zip(unique.tolist(), counts.tolist()))}"


def print_dataset(name, scan, summary):
    print(f"\n=== {name} ===")
    print(f"header={scan['header']}")
    print(f"field_counts={dict(scan['field_counts'])}")
    print(f"value_status={dict(scan['value_status'])}")
    print(f"rows_by_invalid_kpi_count={dict(scan['nil_pattern'])}")
    print(f"cells={summary['cells']} records_per_cell: {describe_int(summary['lengths'])}")
    print(f"span_hours_per_cell: {describe_int(summary['spans'])}")
    print(f"time_range={summary['global_min']} .. {summary['global_max']}")
    print(f"parse_errors={summary['parse_errors']} non_hour={summary['non_hour_timestamps']} "
          f"raw_order_violations={summary['raw_order_violations']}")
    print(f"duplicates={summary['duplicate_rows']} duplicate_conflicts={summary['duplicate_conflicts']} "
          f"missing_hours_inside_spans={summary['missing_hours']}")
    print(f"gap_sizes_hours={dict(summary['gap_sizes'])}")
    for cell, gaps in summary["cells_with_gap"][:10]:
        print(f"gap cell={cell}: {gaps[:5]}")


def main():
    train = scan_series_csv(TRAIN_PATH, is_test=False)
    test = scan_series_csv(TEST_PATH, is_test=True)
    train_summary = summarize_groups(train["groups"])
    test_summary = summarize_groups(test["groups"])
    print_dataset("train_data.csv", train, train_summary)
    print_dataset("test_data.csv", test, test_summary)

    chunk_issues, prediction_starts = summarize_test_chunks(test["raw_rows"])
    print("\n=== test chunks ===")
    print(f"chunks={len(test['raw_rows']) // 336} remainder={len(test['raw_rows']) % 336}")
    print(f"issues={chunk_issues[:20]} total_issues={len(chunk_issues)}")
    print(f"prediction_starts={dict(sorted(prediction_starts.items()))}")

    params, duplicates, invalid_numeric, sites = scan_parameter()
    train_cells = set(train["groups"])
    test_cells = set(test["groups"])
    print("\n=== parameter.csv ===")
    print(f"cells={len(params)} duplicates={duplicates} invalid_numeric={dict(invalid_numeric)}")
    print(f"missing_train_cells={sorted(train_cells - set(params))[:20]} count={len(train_cells - set(params))}")
    print(f"missing_test_cells={sorted(test_cells - set(params))[:20]} count={len(test_cells - set(params))}")
    print(f"sites={len(sites)} multi_sector_sites={sum(len(v) > 1 for v in sites.values())} "
          f"max_sectors={max(map(len, sites.values()))}")

    dates, bad_dates, missing_tokens = scan_weather()
    print("\n=== weather.csv ===")
    print(f"dates={len(dates)} range={min(dates)}..{max(dates)} duplicates={sum(v - 1 for v in dates.values())}")
    print(f"bad_dates={bad_dates} missing_tokens={dict(missing_tokens)}")


if __name__ == "__main__":
    main()

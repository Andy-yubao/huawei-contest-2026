"""数据加载、NIL填充、训练/验证切分、标准化

Handles data corruption:
  - Malformed rows (wrong field count): skipped with warning
  - Non-numeric KPI values (garbled text): treated as NIL
  - Negative KPI values (physically impossible): treated as NIL
  - Duplicate timestamps per cell: first occurrence kept
  - Out-of-order times: sorted per cell
"""

import numpy as np
import csv
import os
from collections import defaultdict
from datetime import datetime

try:
    from .model.history_imputation import fill_history_nil
except ImportError:
    from model.history_imputation import fill_history_nil

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '线上阶段数据集', 'AI数据集')


def parse_timestamp(value):
    """Parse the official hourly timestamp into a real datetime object."""
    return datetime.strptime(value.strip(), '%Y/%m/%d %H:%M')


def _parse_kpi(val_str):
    """Parse a single KPI value from string. Returns float64 or np.nan."""
    val_str = val_str.strip()
    if val_str == 'NIL' or val_str == '':
        return np.nan
    try:
        v = float(val_str)
        if v < 0:
            return np.nan  # physically impossible (activated users, PRB usage)
        return np.float64(v)
    except ValueError:
        return np.nan  # garbled text → treat as NIL


def _extract_hour(time_str):
    """Extract hour (0-23) from time string like '2024/7/20 0:00'."""
    try:
        # Format: "YYYY/M/D H:00"
        time_part = time_str.strip().split(' ')[1]  # "H:00"
        return int(time_part.split(':')[0])
    except (IndexError, ValueError):
        return -1  # unparseable


def load_train_data(filepath=None, return_report=False):
    """Read train_data.csv, group by cell name, return dict.

    Returns:
        dict: {cell_name: [{'time': str, 'timestamp': datetime,
                            'cell': str, 'kpis': np.array([4], float64)}, ...]}
              Records are stably sorted by parsed datetime per cell.
    """
    if filepath is None:
        filepath = os.path.join(DATA_DIR, 'train_data.csv')
    groups = defaultdict(list)
    corrupt_count = 0
    invalid_time_count = 0

    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        headers = next(reader)  # skip header line

        for row in reader:
            if len(row) < 6:
                corrupt_count += 1
                continue  # skip malformed rows

            time_str = row[0].strip()
            cell_name = row[1].strip()

            try:
                timestamp = parse_timestamp(time_str)
            except ValueError:
                invalid_time_count += 1
                continue

            # Parse 4 KPIs: columns 2-5
            kpis = np.array([_parse_kpi(row[i]) for i in range(2, 6)], dtype=np.float64)

            groups[cell_name].append({
                'time': time_str,
                'timestamp': timestamp,
                'cell': cell_name,
                'kpis': kpis
            })

    if corrupt_count > 0:
        print(f'[load_train_data] Skipped {corrupt_count} malformed rows')
    if invalid_time_count > 0:
        print(f'[load_train_data] Skipped {invalid_time_count} rows with invalid timestamps')

    # Python's list sort is stable. Duplicate resolution therefore remains
    # tied to original CSV order: keep the first occurrence deterministically.
    duplicate_count = 0
    duplicate_cells = defaultdict(int)
    for cell_name in groups:
        records = groups[cell_name]
        records.sort(key=lambda x: x['timestamp'])
        # Remove duplicate timestamps (keep first)
        seen_times = set()
        deduped = []
        for rec in records:
            if rec['timestamp'] not in seen_times:
                seen_times.add(rec['timestamp'])
                deduped.append(rec)
            else:
                duplicate_count += 1
                duplicate_cells[cell_name] += 1
        groups[cell_name] = deduped

    if duplicate_count > 0:
        details = ', '.join(
            f'{cell}:{count}' for cell, count in sorted(duplicate_cells.items())
        )
        print(f'[load_train_data] WARNING: detected {duplicate_count} duplicate '
              f'cell+timestamp rows; kept first CSV occurrence ({details})')

    print(f'[load_train_data] Loaded {len(groups)} cells, '
          f'{sum(len(v) for v in groups.values())} total records')
    result = dict(groups)
    report = {
        'malformed_rows': corrupt_count,
        'invalid_timestamps': invalid_time_count,
        'duplicate_rows': duplicate_count,
        'duplicate_cells': dict(duplicate_cells),
    }
    return (result, report) if return_report else result


def fill_nil(groups):
    """Three-stage NIL filling per cell.

    Stage 1: Forward fill per KPI column per cell.
    Stage 2: Backward fill (for leading NILs).
    Stage 3: Per-hour historical mean across all cells (fallback for all-NIL columns).

    Also records the original NIL mask (1.0 = was NIL, 0.0 = was present).

    Args:
        groups: dict from load_train_data()

    Returns:
        dict: {cell_name: {
            'kpis': np.array([n, 4], float64),
            'nil_mask': np.array([n, 4], float64),
            'times': [str]
        }}
    """
    result = {}

    for cell_name, records in groups.items():
        n = len(records)
        if n == 0:
            continue

        times = [r['time'] for r in records]
        timestamps = [r['timestamp'] for r in records]
        cells = [r.get('cell', cell_name) for r in records]
        kpis = np.array([r['kpis'] for r in records], dtype=np.float64)  # [n, 4]

        # Record original NIL positions
        nil_mask = np.isnan(kpis).astype(np.float64)  # [n, 4]

        # Stage 1: Forward fill (propagate last valid observation forward)
        for col in range(4):
            last_valid = np.nan
            for i in range(n):
                if np.isnan(kpis[i, col]):
                    if not np.isnan(last_valid):
                        kpis[i, col] = last_valid
                else:
                    last_valid = kpis[i, col]

        # Stage 2: Backward fill (for leading NILs)
        for col in range(4):
            next_valid = np.nan
            for i in range(n - 1, -1, -1):
                if np.isnan(kpis[i, col]):
                    if not np.isnan(next_valid):
                        kpis[i, col] = next_valid
                else:
                    next_valid = kpis[i, col]

        result[cell_name] = {
            'kpis': kpis,
            'nil_mask': nil_mask,
            'times': times,
            'timestamps': timestamps,
            'cells': cells,
        }

    # Stage 3: Per-hour historical mean (for cells where a column is still all-NaN)
    # Compute mean per hour (0-23) across all cells
    hour_sums = defaultdict(lambda: np.zeros(4, dtype=np.float64))
    hour_counts = defaultdict(lambda: np.zeros(4, dtype=np.float64))

    for cell_name, data in result.items():
        kpis = data['kpis']
        times = data['times']
        for i in range(kpis.shape[0]):
            hour = _extract_hour(times[i])
            if hour < 0:
                continue
            for col in range(4):
                if not np.isnan(kpis[i, col]):
                    hour_sums[hour][col] += kpis[i, col]
                    hour_counts[hour][col] += 1.0

    hour_means = {}
    for hour in range(24):
        means = np.zeros(4, dtype=np.float64)
        for col in range(4):
            if hour_counts[hour][col] > 0:
                means[col] = hour_sums[hour][col] / hour_counts[hour][col]
            else:
                means[col] = 0.0
        hour_means[hour] = means

    # Apply Stage 3 filling
    stage3_fill_count = 0
    for cell_name, data in result.items():
        kpis = data['kpis']
        times = data['times']
        for i in range(kpis.shape[0]):
            hour = _extract_hour(times[i])
            if hour < 0:
                continue
            for col in range(4):
                if np.isnan(kpis[i, col]):
                    kpis[i, col] = hour_means[hour][col]
                    stage3_fill_count += 1

    if stage3_fill_count > 0:
        print(f'[fill_nil] Stage 3 (per-hour mean): filled {stage3_fill_count} remaining NILs')

    return result


def load_test_data():
    """Read test_data.csv. Each group of 336 consecutive rows with same cell name
    is one test sample. Returns list of samples.

    Returns:
        list: [{'cell': str, 'records': [{'time': str, 'kpis': np.array([4])}, ...]}, ...]
    """
    filepath = os.path.join(DATA_DIR, 'test_data.csv')
    all_records = []
    corrupt_count = 0

    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        headers = next(reader)  # skip header

        for row in reader:
            if len(row) < 6:
                corrupt_count += 1
                continue

            time_str = row[0].strip()
            cell_name = row[1].strip()
            kpis = np.array([_parse_kpi(row[i]) for i in range(2, 6)], dtype=np.float64)

            all_records.append({
                'time': time_str,
                'cell': cell_name,
                'kpis': kpis
            })

    if corrupt_count > 0:
        print(f'[load_test_data] Skipped {corrupt_count} malformed rows')

    # Split into fixed 336-row chunks. The data guarantees each 336-row
    # block is homogeneous by cell and time-continuous. Adjacent blocks may
    # share the same cell but are independent test samples.
    samples = []
    CHUNK_SIZE = 336
    i = 0
    while i + CHUNK_SIZE <= len(all_records):
        chunk = all_records[i:i + CHUNK_SIZE]
        cell = chunk[0]['cell']
        records = [{'time': r['time'], 'kpis': r['kpis']} for r in chunk]
        samples.append({
            'cell': cell,
            'records': records
        })
        i += CHUNK_SIZE

    # If there are leftover rows (partial chunk due to data corruption), skip them
    leftover = len(all_records) % CHUNK_SIZE
    if leftover > 0:
        print(f'[load_test_data] Warning: {leftover} leftover rows '
              f'(not a multiple of {CHUNK_SIZE}), skipped')

    print(f'[load_test_data] Loaded {len(samples)} test samples '
          f'({sum(s["records"].__len__() for s in samples)} total rows)')
    return samples


def load_parameter():
    """Read parameter.csv. Returns dict mapping cell name to static parameters.

    Returns:
        dict: {cell_name: {'azimuth': float, 'scene': str, 'x': float, 'y': float}}
    """
    filepath = os.path.join(DATA_DIR, 'parameter.csv')
    params = {}
    corrupt_count = 0

    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        headers = next(reader)
        # Col 0: 标准小区名称
        # Col 1: 方位角
        # Col 2: 覆盖场景
        # Col 3: 横坐标（KM）  -- full-width parentheses
        # Col 4: 纵坐标（KM）  -- full-width parentheses

        for row in reader:
            if len(row) < 5:
                corrupt_count += 1
                continue

            cell_name = row[0].strip()
            if not cell_name:
                corrupt_count += 1
                continue

            try:
                azimuth = float(row[1].strip()) if row[1].strip() else 0.0
                scene = row[2].strip()
                x = float(row[3].strip()) if row[3].strip() else 0.0
                y = float(row[4].strip()) if row[4].strip() else 0.0
            except ValueError:
                corrupt_count += 1
                continue

            params[cell_name] = {
                'azimuth': azimuth,
                'scene': scene if scene else '未知',
                'x': x,
                'y': y
            }

    if corrupt_count > 0:
        print(f'[load_parameter] Skipped {corrupt_count} malformed rows')
    print(f'[load_parameter] Loaded {len(params)} cells')
    return params


def load_weather():
    """Read weather.csv. Returns dict mapping date string to weather features.

    Date format in CSV: YYYYMMDD (e.g. '20241117')

    Returns:
        dict: {date_str: {
            'weather_type': str,
            'temp_max': float,
            'temp_min': float,
            'temp_avg': float,
            'humidity_rel': float,
            'humidity_abs': float,
            'precipitation': float,
            'wind_speed': float,
            'wind_max': float
        }}
    """
    filepath = os.path.join(DATA_DIR, 'weather.csv')
    weather = {}
    corrupt_count = 0

    with open(filepath, 'r', encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        headers = next(reader)
        # Col 0: 日期(date)
        # Col 1: 天气(weather)
        # Col 2: 最高温度 ℃(maxTemperature ℃)
        # Col 3: 最低温度 ℃(minTemperature ℃)
        # Col 4: 平均温度 ℃(averageTemperature ℃)
        # Col 5: 相对湿度 %(relativeHumidity %)
        # Col 6: 绝对湿度 g/m³(absoluteHumidity g/m³)
        # Col 7: 降水量 mm(precipitation mm)
        # Col 8: 风速 km/h(windSpeed km/h)
        # Col 9: 最大风速 km/h(maxWindSpeed km/h)

        for row in reader:
            if len(row) < 10:
                corrupt_count += 1
                continue

            date_str = row[0].strip()
            if not date_str:
                corrupt_count += 1
                continue

            try:
                weather_type = row[1].strip()
                temp_max = float(row[2].strip()) if row[2].strip() else np.nan
                temp_min = float(row[3].strip()) if row[3].strip() else np.nan
                temp_avg = float(row[4].strip()) if row[4].strip() else np.nan
                humidity_rel = float(row[5].strip()) if row[5].strip() else np.nan
                humidity_abs = float(row[6].strip()) if row[6].strip() else np.nan
                precipitation = float(row[7].strip()) if row[7].strip() else 0.0
                wind_speed = float(row[8].strip()) if row[8].strip() else np.nan
                wind_max = float(row[9].strip()) if row[9].strip() else np.nan
            except ValueError:
                corrupt_count += 1
                continue

            weather[date_str] = {
                'weather_type': weather_type if weather_type else '未知',
                'temp_max': temp_max,
                'temp_min': temp_min,
                'temp_avg': temp_avg,
                'humidity_rel': humidity_rel,
                'humidity_abs': humidity_abs,
                'precipitation': precipitation,
                'wind_speed': wind_speed,
                'wind_max': wind_max
            }

    if corrupt_count > 0:
        print(f'[load_weather] Skipped {corrupt_count} malformed rows')
    print(f'[load_weather] Loaded {len(weather)} days')
    return weather


def build_sliding_windows(filled_groups, input_len=336, output_len=24, stride=24,
                          return_report=False):
    """Build sliding window samples from filled data.

    For each cell, slide a window of input_len hours as X, and the next
    output_len hours as Y. Skip windows where Y contains any NaN.

    Args:
        filled_groups: dict from fill_nil(), each value has 'kpis' [n,4] and 'times' [str]
        input_len: input window length in hours (default 336 = 14 days)
        output_len: prediction horizon in hours (default 24 = 1 day)
        stride: step between windows in hours (default 24)

    Returns:
        list: [{'cell': str, 'start_idx': int,
                'X': np.array([336, 4]), 'Y': np.array([24, 4])}, ...]
    """
    windows = []
    skipped = []
    total_candidates = 0
    expected_step = np.timedelta64(1, 'h')

    for cell_name, data in filled_groups.items():
        kpis = data['kpis']  # [n, 4]
        n = kpis.shape[0]
        times = data.get('times', [])
        timestamps = data.get('timestamps')
        if timestamps is None:
            try:
                timestamps = [parse_timestamp(value) for value in times]
            except ValueError as exc:
                raise ValueError(f'cell {cell_name} has an invalid timestamp') from exc
        timestamps = np.asarray(timestamps, dtype='datetime64[h]')
        row_cells = data.get('cells', [cell_name] * n)

        if len(times) != n or len(timestamps) != n or len(row_cells) != n:
            raise ValueError(
                f'cell {cell_name} has inconsistent lengths: '
                f'kpis={n}, times={len(times)}, timestamps={len(timestamps)}, '
                f'cells={len(row_cells)}'
            )

        start = 0
        while start + input_len + output_len <= n:
            total_candidates += 1
            end = start + input_len + output_len
            window_timestamps = timestamps[start:end]
            window_cells = row_cells[start:end]
            problems = []

            if any(value != cell_name for value in window_cells):
                problems.append('mixed cells')

            deltas = np.diff(window_timestamps)
            bad_steps = np.flatnonzero(deltas != expected_step)
            if len(bad_steps):
                examples = []
                for offset in bad_steps[:3]:
                    left = str(window_timestamps[offset])
                    right = str(window_timestamps[offset + 1])
                    examples.append(f'{left}->{right} ({deltas[offset]})')
                problems.append('non-contiguous timestamps: ' + '; '.join(examples))

            if problems:
                skipped.append({
                    'cell': cell_name,
                    'start_idx': start,
                    'start_time': times[start],
                    'problems': problems,
                })
                start += stride
                continue

            X = kpis[start:start + input_len]    # [336, 4]
            Y = kpis[start + input_len:start + input_len + output_len]  # [24, 4]

            # Skip if Y has any NaN (should not happen after fill_nil, but be safe)
            if not np.any(np.isnan(Y)):
                windows.append({
                    'cell': cell_name,
                    'start_idx': start,
                    'X': X.copy(),
                    'Y': Y.copy(),
                    'times': list(times[start:end]),
                    'timestamps': window_timestamps.copy(),
                })

            start += stride

    for item in skipped:
        print(f'[build_sliding_windows] Skipped cell={item["cell"]} '
              f'start={item["start_time"]}: {" | ".join(item["problems"])}')
    print(f'[build_sliding_windows] Generated {len(windows)} samples '
          f'from {len(filled_groups)} cells; skipped {len(skipped)} of '
          f'{total_candidates} candidates')
    report = {
        'total_candidates': total_candidates,
        'valid_windows': len(windows),
        'skipped_windows': len(skipped),
        'skipped': skipped,
    }
    return (windows, report) if return_report else windows


def build_masked_training_windows(raw_groups, input_len=336, output_len=24,
                                  stride=24, return_report=False):
    """Build v2 samples while keeping raw target NIL values and masks.

    Only the candidate's [336,4] history is sent to the shared imputer. The
    following [24,4] target remains untouched. The legacy window builder stays
    available for v1 compatibility and first-stage baseline regression.
    """
    if input_len != 336 or output_len != 24:
        raise ValueError('masked training windows require 336 history + 24 target hours')

    windows = []
    skipped = []
    total_candidates = 0
    expected_step = np.timedelta64(1, 'h')

    for cell_name, records in raw_groups.items():
        values = np.asarray([record['kpis'] for record in records], dtype=np.float64)
        times = [record['time'] for record in records]
        timestamps = np.asarray(
            [record['timestamp'] for record in records], dtype='datetime64[h]'
        )
        row_cells = [record.get('cell', cell_name) for record in records]
        count = len(records)

        for start in range(0, count - input_len - output_len + 1, stride):
            total_candidates += 1
            end = start + input_len + output_len
            window_timestamps = timestamps[start:end]
            problems = []

            if any(value != cell_name for value in row_cells[start:end]):
                problems.append('mixed cells')

            deltas = np.diff(window_timestamps)
            bad_steps = np.flatnonzero(deltas != expected_step)
            if len(bad_steps):
                examples = []
                for offset in bad_steps[:3]:
                    examples.append(
                        f'{window_timestamps[offset]}->{window_timestamps[offset + 1]} '
                        f'({deltas[offset]})'
                    )
                problems.append('non-contiguous timestamps: ' + '; '.join(examples))

            if problems:
                skipped.append({
                    'cell': cell_name,
                    'start_idx': start,
                    'start_time': times[start],
                    'problems': problems,
                })
                continue

            history_raw = values[start:start + input_len].copy()
            target_raw = values[start + input_len:end].copy()
            history_times = times[start:start + input_len]
            history_filled = fill_history_nil(history_raw, history_times)

            windows.append({
                'cell': cell_name,
                'start_idx': start,
                'X': history_filled,
                'Y': target_raw,
                'history_raw': history_raw,
                'history_filled': history_filled,
                'history_mask': np.isfinite(history_raw),
                'target_raw': target_raw,
                'target_mask': np.isfinite(target_raw),
                'times': list(times[start:end]),
                'timestamps': window_timestamps.copy(),
            })

    for item in skipped:
        print(f'[build_masked_training_windows] Skipped cell={item["cell"]} '
              f'start={item["start_time"]}: {" | ".join(item["problems"])}')
    print(f'[build_masked_training_windows] Generated {len(windows)} samples '
          f'from {len(raw_groups)} cells; skipped {len(skipped)} of '
          f'{total_candidates} candidates')
    report = {
        'total_candidates': total_candidates,
        'valid_windows': len(windows),
        'skipped_windows': len(skipped),
        'skipped': skipped,
    }
    return (windows, report) if return_report else windows

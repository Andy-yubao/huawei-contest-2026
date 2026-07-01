"""Read-only baselines after datetime sorting and contiguous-window repair.

This script intentionally keeps the current history NIL filling policy but
restores raw target NIL values before calling the official local evaluator.
It does not train a model or write any artifact.
"""

from __future__ import annotations

import numpy as np

try:
    from .data_pipeline import build_sliding_windows, fill_nil, load_train_data
    from .evaluation import compute_mapeauc
except ImportError:  # Direct execution: python p1_predict/baseline_time_audit.py
    from data_pipeline import build_sliding_windows, fill_nil, load_train_data
    from evaluation import compute_mapeauc


DATE_BOUNDARY = np.datetime64('2024-08-15', 'h')


def build_audit_arrays():
    raw = load_train_data()
    filled = fill_nil(raw)
    windows, report = build_sliding_windows(filled, return_report=True)

    histories = []
    raw_targets = []
    prediction_times = []
    cells = []
    for sample in windows:
        cell = sample['cell']
        start = sample['start_idx']
        histories.append(sample['X'])
        raw_targets.append(np.asarray([
            record['kpis'] for record in raw[cell][start + 336:start + 360]
        ], dtype=np.float64))
        prediction_times.append(sample['timestamps'][336])
        cells.append(cell)

    histories = np.asarray(histories, dtype=np.float64)
    raw_targets = np.asarray(raw_targets, dtype=np.float64)
    prediction_times = np.asarray(prediction_times, dtype='datetime64[h]')
    cells = np.asarray(cells)

    order = np.argsort(prediction_times, kind='stable')
    return (
        histories[order], raw_targets[order], prediction_times[order],
        cells[order], report,
    )


def make_predictions(histories):
    seasonal = histories.reshape(-1, 14, 24, 4)
    recent_seven = histories[:, -168:, :].reshape(-1, 7, 24, 4)
    return {
        'previous_day': histories[:, -24:, :],
        'previous_week': histories[:, -168:-144, :],
        'mean_14d': seasonal.mean(axis=1),
        'median_14d': np.median(seasonal, axis=1),
        'median_7d': np.median(recent_seven, axis=1),
    }


def evaluate_split(name, mask, histories, targets, prediction_times):
    selected_times = prediction_times[mask]
    print(f'\n=== {name} ===')
    print(f'samples={int(mask.sum())} prediction_range='
          f'{selected_times.min()}..{selected_times.max()}')
    print('baseline,MAPEAUC,Score,R0.2,R0.3,R0.4,R0.5,n_final')
    for baseline, prediction in make_predictions(histories[mask]).items():
        score, details = compute_mapeauc(
            targets[mask].reshape(-1, 4), prediction.reshape(-1, 4)
        )
        ratios = details['ratios']
        print(f'{baseline},{score:.8f},{details["score"]:.4f},'
              f'{ratios[0.2]:.8f},{ratios[0.3]:.8f},'
              f'{ratios[0.4]:.8f},{ratios[0.5]:.8f},{details["n_final"]}')


def main():
    histories, targets, prediction_times, cells, report = build_audit_arrays()
    del cells
    count = len(histories)
    split = int(count * 0.8)
    sample_mask = np.arange(count) >= split
    date_mask = prediction_times >= DATE_BOUNDARY

    split_day = prediction_times[split].astype('datetime64[D]')
    same_day_train = int(np.sum(
        (prediction_times.astype('datetime64[D]') == split_day) & ~sample_mask
    ))
    same_day_val = int(np.sum(
        (prediction_times.astype('datetime64[D]') == split_day) & sample_mask
    ))

    print('=== contiguous-window audit ===')
    print(f'candidates={report["total_candidates"]} '
          f'valid={report["valid_windows"]} skipped={report["skipped_windows"]}')
    for item in report['skipped']:
        print(f'skipped cell={item["cell"]} start={item["start_time"]} '
              f'reason={" | ".join(item["problems"])}')
    print(f'sample_80_20 split_index={split} last_train={prediction_times[split - 1]} '
          f'first_val={prediction_times[split]} split_day_train={same_day_train} '
          f'split_day_val={same_day_val}')
    print(f'full_date_boundary={DATE_BOUNDARY.astype("datetime64[D]")} '
          f'train={int((~date_mask).sum())} val={int(date_mask.sum())}')

    evaluate_split(
        'A_sample_80_20', sample_mask, histories, targets, prediction_times
    )
    evaluate_split(
        'B_full_date_2024-08-15', date_mask, histories, targets, prediction_times
    )


if __name__ == '__main__':
    main()

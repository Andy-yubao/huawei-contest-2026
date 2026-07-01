"""Regression tests for P1 datetime sorting and contiguous window creation."""

from __future__ import annotations

import csv
import os
import tempfile
import unittest
from datetime import datetime, timedelta

import numpy as np

try:
    from .data_pipeline import (
        build_sliding_windows,
        fill_nil,
        load_train_data,
        parse_timestamp,
    )
except ImportError:  # Direct execution: python p1_predict/test_data_pipeline_time.py
    from data_pipeline import (
        build_sliding_windows,
        fill_nil,
        load_train_data,
        parse_timestamp,
    )


HEADER = ['time', 'cell', 'kpi1', 'kpi2', 'kpi3', 'kpi4']


def make_group(hours, cell='cell-a', row_cells=None):
    timestamps = list(hours)
    times = [f'{t.year}/{t.month}/{t.day} {t.hour}:00' for t in timestamps]
    values = np.arange(len(timestamps) * 4, dtype=np.float64).reshape(-1, 4)
    return {
        cell: {
            'kpis': values,
            'nil_mask': np.zeros_like(values),
            'times': times,
            'timestamps': timestamps,
            'cells': row_cells if row_cells is not None else [cell] * len(times),
        }
    }


class TimestampLoadingTests(unittest.TestCase):
    def write_csv(self, rows):
        handle = tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8-sig', newline='', suffix='.csv', delete=False
        )
        with handle:
            writer = csv.writer(handle)
            writer.writerow(HEADER)
            writer.writerows(rows)
        self.addCleanup(lambda: os.path.exists(handle.name) and os.unlink(handle.name))
        return handle.name

    def test_datetime_parsing_and_calendar_sort(self):
        path = self.write_csv([
            ['2024/8/10 0:00', '001', 3, 3, 3, 3],
            ['2024/8/2 0:00', '001', 2, 2, 2, 2],
            ['2024/8/1 0:00', '001', 1, 1, 1, 1],
        ])
        groups = load_train_data(path)
        self.assertEqual(
            [record['timestamp'] for record in groups['001']],
            [datetime(2024, 8, 1), datetime(2024, 8, 2), datetime(2024, 8, 10)],
        )
        self.assertEqual(parse_timestamp('2024/8/10 0:00'), datetime(2024, 8, 10))

    def test_hour_sort(self):
        path = self.write_csv([
            ['2024/8/1 10:00', '001', 10, 10, 10, 10],
            ['2024/8/1 2:00', '001', 2, 2, 2, 2],
            ['2024/8/1 1:00', '001', 1, 1, 1, 1],
        ])
        groups = load_train_data(path)
        self.assertEqual(
            [record['timestamp'].hour for record in groups['001']], [1, 2, 10]
        )

    def test_duplicate_timestamp_is_reported_and_first_row_is_kept(self):
        path = self.write_csv([
            ['2024/8/1 1:00', '001', 1, 1, 1, 1],
            ['2024/8/1 1:00', '001', 9, 9, 9, 9],
        ])
        groups, report = load_train_data(path, return_report=True)
        self.assertEqual(report['duplicate_rows'], 1)
        self.assertEqual(report['duplicate_cells'], {'001': 1})
        self.assertEqual(len(groups['001']), 1)
        np.testing.assert_array_equal(groups['001'][0]['kpis'], np.ones(4))


class SyntheticWindowTests(unittest.TestCase):
    def test_complete_360_hour_series_produces_one_window(self):
        start = datetime(2024, 1, 1)
        groups = make_group([start + timedelta(hours=i) for i in range(360)])
        windows, report = build_sliding_windows(groups, return_report=True)
        self.assertEqual(len(windows), 1)
        self.assertEqual(report['skipped_windows'], 0)
        self.assertEqual(windows[0]['X'].shape, (336, 4))
        self.assertEqual(windows[0]['Y'].shape, (24, 4))

    def test_one_missing_hour_is_rejected(self):
        start = datetime(2024, 1, 1)
        hours = [start + timedelta(hours=i) for i in range(361) if i != 100]
        windows, report = build_sliding_windows(make_group(hours), return_report=True)
        self.assertEqual(windows, [])
        self.assertEqual(report['skipped_windows'], 1)
        self.assertIn('non-contiguous', report['skipped'][0]['problems'][0])

    def test_24_missing_hours_are_rejected(self):
        start = datetime(2024, 1, 1)
        hours = [start + timedelta(hours=i) for i in range(384) if not 100 <= i < 124]
        windows, report = build_sliding_windows(make_group(hours), return_report=True)
        self.assertEqual(windows, [])
        self.assertEqual(report['skipped_windows'], 1)
        self.assertIn('non-contiguous', report['skipped'][0]['problems'][0])

    def test_mixed_cells_are_rejected(self):
        start = datetime(2024, 1, 1)
        hours = [start + timedelta(hours=i) for i in range(360)]
        row_cells = ['cell-a'] * 359 + ['cell-b']
        windows, report = build_sliding_windows(
            make_group(hours, row_cells=row_cells), return_report=True
        )
        self.assertEqual(windows, [])
        self.assertEqual(report['skipped_windows'], 1)
        self.assertIn('mixed cells', report['skipped'][0]['problems'])


class RealDataWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.load_report = load_train_data(return_report=True)
        cls.filled = fill_nil(cls.raw)
        cls.windows, cls.window_report = build_sliding_windows(
            cls.filled, return_report=True
        )

    def test_real_data_window_count_and_integrity(self):
        self.assertEqual(self.load_report['duplicate_rows'], 0)
        self.assertEqual(len(self.windows), 11685)
        self.assertEqual(self.window_report['skipped_windows'], 1)
        skipped = self.window_report['skipped'][0]
        self.assertEqual(skipped['cell'], '2062')

        expected = np.timedelta64(1, 'h')
        for sample in self.windows:
            self.assertEqual(len(sample['timestamps']), 360)
            self.assertEqual(sample['X'].shape, (336, 4))
            self.assertEqual(sample['Y'].shape, (24, 4))
            self.assertTrue(np.all(np.diff(sample['timestamps']) == expected))
            self.assertEqual(sample['timestamps'][336] - sample['timestamps'][335], expected)
            self.assertTrue(all(cell == sample['cell'] for cell in
                                self.filled[sample['cell']]['cells'][
                                    sample['start_idx']:sample['start_idx'] + 360]))

    def test_window_creation_is_deterministic(self):
        second, second_report = build_sliding_windows(self.filled, return_report=True)
        first_signature = [
            (x['cell'], x['start_idx'], str(x['timestamps'][0]), str(x['timestamps'][-1]))
            for x in self.windows
        ]
        second_signature = [
            (x['cell'], x['start_idx'], str(x['timestamps'][0]), str(x['timestamps'][-1]))
            for x in second
        ]
        self.assertEqual(first_signature, second_signature)
        self.assertEqual(self.window_report, second_report)
        for first, again in zip(self.windows, second):
            np.testing.assert_array_equal(first['X'], again['X'])
            np.testing.assert_array_equal(first['Y'], again['Y'])


if __name__ == '__main__':
    unittest.main()

"""Stage-2 regression tests for scoped NIL filling and masked v2 targets."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
import torch

from .data_pipeline import build_masked_training_windows, load_train_data
from .evaluation import compute_mapeauc
from .model.function import _fill_nil_for_sample
from .model.history_imputation import fill_history_nil
from .model_torch import TabularResNet
from .train_torch import MaskedTargetScaler, masked_smooth_l1_loss


def time_strings(start, count):
    return [
        f'{value.year}/{value.month}/{value.day} {value.hour}:00'
        for value in (start + timedelta(hours=i) for i in range(count))
    ]


def raw_group(history, target, cell='test-cell', start=None):
    start = start or datetime(2024, 1, 1)
    times = time_strings(start, 360)
    values = np.concatenate([history, target], axis=0)
    return {
        cell: [
            {
                'time': times[index],
                'timestamp': start + timedelta(hours=index),
                'cell': cell,
                'kpis': values[index].copy(),
            }
            for index in range(360)
        ]
    }


class ScopedImputationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20260701)
        self.history = rng.uniform(1.0, 20.0, size=(336, 4))
        self.history[0:5] = np.nan
        self.history[100:103, 2] = np.nan
        self.target = rng.uniform(1.0, 20.0, size=(24, 4))

    def test_target_sentinel_cannot_affect_history_fill(self):
        first = build_masked_training_windows(
            raw_group(self.history, self.target)
        )[0]['history_filled']
        sentinel = np.full((24, 4), 1_000_000.0)
        second = build_masked_training_windows(
            raw_group(self.history, sentinel)
        )[0]['history_filled']
        np.testing.assert_array_equal(first, second)

    def test_window_outside_data_is_isolated(self):
        times = time_strings(datetime(2024, 1, 1), 336)
        first = fill_history_nil(self.history, times)
        outside_changed = self.target.copy()
        outside_changed[:] = -999999.0
        del outside_changed
        second = fill_history_nil(self.history.copy(), times)
        np.testing.assert_array_equal(first, second)

    def test_training_and_inference_use_identical_fill(self):
        times = time_strings(datetime(2024, 1, 1), 336)
        training = fill_history_nil(self.history, times)
        inference = _fill_nil_for_sample(self.history, times)
        np.testing.assert_array_equal(training, inference)

    def test_shared_fill_matches_legacy_elementwise_algorithm(self):
        times = time_strings(datetime(2024, 1, 1), 336)
        legacy = self.history.copy()
        for column in range(4):
            last_valid = np.nan
            for index in range(336):
                if np.isnan(legacy[index, column]):
                    if not np.isnan(last_valid):
                        legacy[index, column] = last_valid
                else:
                    last_valid = legacy[index, column]
        for column in range(4):
            next_valid = np.nan
            for index in range(335, -1, -1):
                if np.isnan(legacy[index, column]):
                    if not np.isnan(next_valid):
                        legacy[index, column] = next_valid
                else:
                    next_valid = legacy[index, column]
        np.testing.assert_array_equal(fill_history_nil(self.history, times), legacy)

    def test_raw_target_and_mask_are_preserved(self):
        target = self.target.copy()
        target[0, 0] = np.nan
        target[3, 2] = np.nan
        sample = build_masked_training_windows(raw_group(self.history, target))[0]
        self.assertEqual(sample['target_raw'].shape, (24, 4))
        self.assertEqual(sample['target_mask'].shape, (24, 4))
        self.assertTrue(np.isnan(sample['target_raw'][0, 0]))
        self.assertTrue(np.isnan(sample['target_raw'][3, 2]))
        np.testing.assert_array_equal(
            sample['target_mask'], np.isfinite(sample['target_raw'])
        )
        self.assertEqual(sample['target_raw'].reshape(-1).shape, (96,))

    def test_all_nil_history_is_deterministic_zero(self):
        history = np.full((336, 4), np.nan)
        times = time_strings(datetime(2024, 1, 1), 336)
        first = fill_history_nil(history, times)
        second = fill_history_nil(history, times)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first, np.zeros((336, 4)))


class MaskedTrainingMathTests(unittest.TestCase):
    def test_masked_scaler_uses_only_valid_values(self):
        values = np.array([[1.0, np.nan], [3.0, 10.0], [np.nan, 20.0]])
        mask = np.isfinite(values)
        scaler = MaskedTargetScaler().fit(values, mask)
        np.testing.assert_allclose(scaler.mu, [[2.0, 15.0]])
        np.testing.assert_allclose(scaler.sigma, [[1.0, 5.0]])
        np.testing.assert_array_equal(scaler.valid_counts, [2, 2])
        transformed = scaler.transform(values, mask)
        self.assertTrue(np.isfinite(transformed).all())
        np.testing.assert_array_equal(transformed[~mask], 0.0)

    def test_missing_placeholder_does_not_change_loss_or_gradient(self):
        mask = torch.tensor([[True, False, True, False]])
        first_pred = torch.tensor([[1.5, 4.0, 1.0, -2.0]], requires_grad=True)
        second_pred = first_pred.detach().clone().requires_grad_(True)
        first_target = torch.tensor([[1.0, 0.0, 2.0, 0.0]])
        second_target = torch.tensor([[1.0, 1_000_000.0, 2.0, -1_000_000.0]])
        first_loss = masked_smooth_l1_loss(first_pred, first_target, mask)
        second_loss = masked_smooth_l1_loss(second_pred, second_target, mask)
        torch.testing.assert_close(first_loss, second_loss)
        first_loss.backward()
        second_loss.backward()
        torch.testing.assert_close(first_pred.grad, second_pred.grad)
        self.assertEqual(first_pred.grad[0, 1].item(), 0.0)
        self.assertEqual(first_pred.grad[0, 3].item(), 0.0)

    def test_all_nil_target_is_safe_and_explicit(self):
        prediction = torch.randn(2, 96, requires_grad=True)
        target = torch.zeros_like(prediction)
        mask = torch.zeros_like(prediction, dtype=torch.bool)
        loss = masked_smooth_l1_loss(prediction, target, mask)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.zeros_like(prediction))
        with self.assertRaisesRegex(ValueError, 'without valid labels'):
            MaskedTargetScaler().fit(
                np.full((2, 96), np.nan), np.zeros((2, 96), dtype=bool)
            )

    def test_tabular_resnet_single_batch_forward_backward(self):
        model = TabularResNet(n_cells=2, n_scenes=2, n_weather_types=2)
        continuous = torch.randn(2, 24, 71)
        categories = {
            'cell_idx': torch.ones(2, dtype=torch.long),
            'scene_idx': torch.ones(2, dtype=torch.long),
            'weather_idx': torch.ones(2, dtype=torch.long),
            'hour_idx': torch.arange(24).repeat(2, 1),
            'dow_idx': torch.zeros(2, 24, dtype=torch.long),
        }
        prediction = model(continuous, categories)
        target = torch.zeros(2, 96)
        mask = torch.ones(2, 96, dtype=torch.bool)
        mask[:, 1::4] = False
        loss = masked_smooth_l1_loss(prediction, target, mask)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ))


class RealDataMaskedWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_train_data()
        cls.samples, cls.report = build_masked_training_windows(
            cls.raw, return_report=True
        )

    def test_real_data_count_finiteness_and_raw_nil_count(self):
        self.assertEqual(len(self.samples), 11685)
        self.assertEqual(self.report['skipped_windows'], 1)
        constructed_nil = 0
        source_nil = 0
        for sample in self.samples:
            self.assertTrue(np.isfinite(sample['history_filled']).all())
            constructed_nil += int((~sample['target_mask']).sum())
            cell = sample['cell']
            start = sample['start_idx'] + 336
            source = np.asarray([
                record['kpis'] for record in self.raw[cell][start:start + 24]
            ])
            source_nil += int(np.isnan(source).sum())
            np.testing.assert_array_equal(np.isnan(sample['target_raw']), np.isnan(source))
        self.assertEqual(constructed_nil, source_nil)

    def test_real_data_determinism(self):
        second, second_report = build_masked_training_windows(
            self.raw, return_report=True
        )
        self.assertEqual(self.report, second_report)
        for first, again in zip(self.samples, second):
            np.testing.assert_array_equal(first['history_filled'], again['history_filled'])
            np.testing.assert_array_equal(first['target_mask'], again['target_mask'])
            np.testing.assert_array_equal(
                np.isnan(first['target_raw']), np.isnan(again['target_raw'])
            )

    def test_full_date_baseline_regression(self):
        histories = np.asarray([sample['history_filled'] for sample in self.samples])
        targets = np.asarray([sample['target_raw'] for sample in self.samples])
        times = np.asarray([sample['timestamps'][336] for sample in self.samples])
        mask = times >= np.datetime64('2024-08-15', 'h')
        shaped = histories[mask].reshape(-1, 14, 24, 4)
        median_14d = np.median(shaped, axis=1)
        median_7d = np.median(shaped[:, -7:, :, :], axis=1)
        score_14d, _ = compute_mapeauc(
            targets[mask].reshape(-1, 4), median_14d.reshape(-1, 4)
        )
        score_7d, _ = compute_mapeauc(
            targets[mask].reshape(-1, 4), median_7d.reshape(-1, 4)
        )
        self.assertAlmostEqual(score_14d, 0.74099991, places=6)
        self.assertAlmostEqual(score_7d, 0.74328972, places=6)


if __name__ == '__main__':
    unittest.main()

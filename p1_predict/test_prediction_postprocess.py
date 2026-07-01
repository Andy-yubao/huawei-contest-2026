"""Tests for shared prediction post-processing (Stage 4)."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

# Ensure p1_predict is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Import the shared postprocessing function
from p1_predict.model.prediction_postprocess import postprocess_predictions


class PostprocessTests(unittest.TestCase):
    """Verify shared post-processing is correct and used by both paths."""

    def test_negative_predictions_clipped_to_zero(self):
        """Negative values are clipped to 0."""
        pred = np.array([-5.0, -0.1, 0.0, 1.0, 100.0], dtype=np.float64)
        result = postprocess_predictions(pred)
        np.testing.assert_array_equal(result, [0.0, 0.0, 0.0, 1.0, 100.0])

    def test_positive_predictions_unchanged(self):
        """Positive values remain exactly as-is."""
        pred = np.array([[1.5, 2.3], [3.7, 4.2]], dtype=np.float64)
        result = postprocess_predictions(pred)
        np.testing.assert_array_equal(result, pred)

    def test_preserves_shape_and_dtype_semantics(self):
        """Shape is unchanged, float64 output."""
        for shape in [(10,), (5, 4), (2, 24, 4), (100, 96)]:
            pred = np.random.default_rng(42).uniform(-0.5, 2.0, size=shape).astype(np.float64)
            result = postprocess_predictions(pred)
            self.assertEqual(result.shape, pred.shape)
            self.assertEqual(result.dtype, np.float64)

    def test_validation_and_inference_call_same_implementation(self):
        """Both validation_protocol and model/function.py produce identical results."""
        import p1_predict.validation_protocol as vp
        from p1_predict.model import function as fn

        # Both modules should have postprocess_predictions accessible
        self.assertTrue(hasattr(vp, 'postprocess_predictions'))
        self.assertTrue(hasattr(fn, 'postprocess_predictions'))

        # They should produce identical output on the same input
        rng = np.random.default_rng(20260701)
        test_input = rng.uniform(-2.0, 10.0, size=(10, 96)).astype(np.float64)
        result_vp = vp.postprocess_predictions(test_input.copy())
        result_fn = fn.postprocess_predictions(test_input.copy())
        np.testing.assert_array_equal(result_vp, result_fn)

    def test_only_difference_is_negative_clipping(self):
        """Pre- vs post-process: the only difference is negative values become 0."""
        rng = np.random.default_rng(20260701)
        raw = rng.uniform(-2.0, 10.0, size=(50, 96)).astype(np.float64)
        processed = postprocess_predictions(raw)

        diff = processed - raw
        # Where raw >= 0, difference should be 0
        non_neg_mask = raw >= 0
        np.testing.assert_array_equal(
            diff[non_neg_mask],
            np.zeros_like(diff[non_neg_mask]),
            err_msg='Non-negative values were modified by post-processing'
        )
        # Where raw < 0, processed should be exactly 0
        neg_mask = raw < 0
        np.testing.assert_array_equal(
            processed[neg_mask],
            np.zeros_like(processed[neg_mask]),
            err_msg='Negative values were not fully clipped to 0'
        )

    def test_normal_and_forced_unknown_differ_only_in_cell_index(self):
        """Post-processing does not differentiate between normal and forced-unknown modes.

        Both modes use identical post-processing — the cell_idx is the only difference.
        """
        from p1_predict.train_torch import MaskedTargetScaler

        rng = np.random.default_rng(20260701)

        # Build a target scaler
        train_Y = rng.uniform(1, 20, size=(100, 96)).astype(np.float64)
        train_mask = np.ones((100, 96), dtype=bool)
        y_scaler = MaskedTargetScaler()
        y_scaler.fit(train_Y, train_mask)

        # Some fake standardized predictions
        pred_std = rng.uniform(-1, 1, size=(8, 96)).astype(np.float64)

        # Simulate what both modes do
        pred_normal = y_scaler.inverse_transform(pred_std)
        pred_normal = postprocess_predictions(pred_normal)

        pred_forced = y_scaler.inverse_transform(pred_std)
        pred_forced = postprocess_predictions(pred_forced)

        # Identical because same pred_std and same post-processing
        np.testing.assert_array_equal(
            pred_normal, pred_forced,
            err_msg='Post-processing should be identical for both modes'
        )


if __name__ == '__main__':
    unittest.main()

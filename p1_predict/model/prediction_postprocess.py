"""Shared prediction post-processing — used by both training-validation and inference.

Provides a single `postprocess_predictions()` function so that validation MAPEAUC
and submission inference apply identical post-processing after inverse-standardising.
"""

from __future__ import annotations

import numpy as np


def postprocess_predictions(pred_raw: np.ndarray) -> np.ndarray:
    """Apply post-processing to raw (inverse-standardised) predictions.

    Current behaviour (may be extended):
      - Convert to numpy array.
      - Clip all values to be non-negative (traffic KPIs cannot be negative).

    Args:
      pred_raw: numpy array of any shape, unconstrained float predictions.

    Returns:
      numpy array of same shape, with all values clamped to [0, +inf).
    """
    pred_raw = np.asarray(pred_raw)
    return np.maximum(pred_raw, 0.0)

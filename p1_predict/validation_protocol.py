"""Validation protocol - date-isolated split, training-only fit, dual-mode eval.

Provides:
  - split_by_prediction_date(): deterministic date-boundary train/val split
  - build_train_only_vocabs(): vocab construction from training cells only
  - validate_dual_mode(): run both normal-cell and forced-unknown-cell validation
"""

from __future__ import annotations

import numpy as np
import os
import sys

try:
    from .evaluation import compute_mapeauc
except ImportError:
    from evaluation import compute_mapeauc

# Import shared post-processing (lives in the submission model/ directory)
_this_dir = os.path.dirname(os.path.abspath(__file__))
_model_dir = os.path.join(_this_dir, 'model')
if _model_dir not in sys.path:
    sys.path.insert(0, _model_dir)
try:
    from prediction_postprocess import postprocess_predictions
except ImportError:
    from model.prediction_postprocess import postprocess_predictions


# ============================================================================
# Date-based split
# ============================================================================
def split_by_prediction_date(pred_times, validation_start="2024-08-15"):
    """Split samples by prediction date boundary.

    Args:
      pred_times: array-like of prediction timestamps. Accepted formats:
        - np.datetime64 (any resolution; converted to hours)
        - int / float absolute hours since 2024-01-01 00:00
      validation_start: date string "YYYY-MM-DD" - first day assigned to validation

    Returns:
      train_indices: np.ndarray of int indices into the original array
      val_indices:   np.ndarray of int indices into the original array
    """
    pred_times = np.asarray(pred_times)

    # Normalise to datetime64[h]
    if pred_times.dtype.kind in ('i', 'f'):
        # Integer/float - absolute hours since epoch
        epoch = np.datetime64('2024-01-01', 'h')
        if pred_times.dtype.kind == 'f':
            pred_times = pred_times.astype(np.int64)
        pred_dt = epoch + pred_times.astype('timedelta64[h]')
    else:
        pred_dt = pred_times.astype('datetime64[h]')

    val_threshold = np.datetime64(validation_start, 'h')
    val_mask = pred_dt >= val_threshold

    train_indices = np.flatnonzero(~val_mask)
    val_indices = np.flatnonzero(val_mask)

    if len(train_indices) == 0:
        raise ValueError('No training samples found - validation_start may be too early')
    if len(val_indices) == 0:
        raise ValueError('No validation samples found - validation_start may be too late')

    # Verify no date overlap
    train_dates = np.unique(pred_dt[train_indices].astype('datetime64[D]'))
    val_dates = np.unique(pred_dt[val_indices].astype('datetime64[D]'))
    overlap = set(str(d) for d in train_dates) & set(str(d) for d in val_dates)
    if overlap:
        raise ValueError(
            f'Train/validation date overlap detected: {sorted(overlap)}. '
            f'Check that prediction dates are correctly parsed.'
        )

    # Verify all train dates < validation_start
    max_train_date = train_dates.max()
    if max_train_date >= val_threshold:
        raise ValueError(
            f'Training set contains dates >= {validation_start}: '
            f'max train date = {max_train_date}'
        )

    # Verify all val dates >= validation_start
    min_val_date = val_dates.min()
    if min_val_date < val_threshold:
        raise ValueError(
            f'Validation set contains dates < {validation_start}: '
            f'min val date = {min_val_date}'
        )

    print(f'[split_by_prediction_date] boundary = {validation_start}')
    print(f'  Train: {len(train_indices)} samples, '
          f'dates {train_dates.min()} -> {train_dates.max()}')
    print(f'  Val:   {len(val_indices)} samples, '
          f'dates {val_dates.min()} -> {val_dates.max()}')
    print(f'  Overlap: none OK')

    return train_indices, val_indices


# ============================================================================
# Training-only vocab construction
# ============================================================================
def build_train_only_vocabs(train_cell_names, params, weather):
    """Build vocabularies from training cells only.

    Cell vocab:   only cells appearing in *train_cell_names* (+ __UNKNOWN__ at 0).
    Scene vocab:  only scenes of those training cells (+ __UNKNOWN__ at 0).
    Weather vocab: all weather types present in *weather* data (+ __UNKNOWN__ at 0).
        Weather is a global lookup table keyed by date; it contains no cell-specific
        information. Building it from all dates keeps the mapping stable.

    Args:
      train_cell_names: iterable of str cell names from training samples
      params: dict cell_name -> {azimuth, scene, x, y}
      weather: dict date_str -> {weather_type, temp_max, ...}

    Returns:
      (cell_vocab, weather_vocab, scene_vocab) - each dict str -> int, 0 = UNKNOWN
    """
    # Cell vocab - training only
    train_cells = sorted(set(train_cell_names))
    cell_vocab = {'__UNKNOWN__': 0}
    for i, c in enumerate(train_cells):
        cell_vocab[c] = i + 1

    # Scene vocab - training cells only
    scenes = set()
    for cell_name in train_cell_names:
        pdata = params.get(cell_name, {})
        sc = pdata.get('scene', '')
        if sc:
            scenes.add(sc)
    scenes = sorted(scenes)
    scene_vocab = {'__UNKNOWN__': 0}
    for i, sc in enumerate(scenes):
        scene_vocab[sc] = i + 1

    # Weather vocab - all dates (global lookup, non-cell-specific)
    weather_types = set()
    for _date_key, wdata in weather.items():
        wt = wdata.get('weather_type', '')
        if wt:
            weather_types.add(wt)
    weather_types = sorted(weather_types)
    weather_vocab = {'__UNKNOWN__': 0}
    for i, wt in enumerate(weather_types):
        weather_vocab[wt] = i + 1

    print(f'[build_train_only_vocabs] cell={len(cell_vocab)} '
          f'scene={len(scene_vocab)} weather={len(weather_vocab)}')
    return cell_vocab, weather_vocab, scene_vocab


# ============================================================================
# Per-mode validation helper
# ============================================================================
def _validate_one_mode(model, X_cont, Y_raw, Y_mask, cat_dict, y_scaler,
                       cell_mode, device):
    """Run one validation pass with a specific cell-index mode.

    Args:
      model: TabularResNet in eval mode
      X_cont: [N, 24, 71] float64 standardized continuous features
      Y_raw:  [N, 96] float64 unstandardized targets (NaN preserved)
      Y_mask: [N, 96] bool target validity mask
      cat_dict: dict with keys cell_idx, scene_idx, weather_idx, hour_idx, dow_idx
      y_scaler: MaskedTargetScaler for inverse transform
      cell_mode: 'normal' or 'forced_unknown'
      device: torch device

    Returns:
      dict with keys: r02, r03, r04, r05, mapeauc, score, valid_hours
    """
    import torch

    # Build category tensors - copy cell_idx to avoid mutating caller
    cell_idx = cat_dict['cell_idx'].copy() if isinstance(
        cat_dict['cell_idx'], np.ndarray
    ) else np.array(cat_dict['cell_idx'], dtype=np.int64)

    if cell_mode == 'forced_unknown':
        cell_idx = np.zeros_like(cell_idx)

    cat = {
        'cell_idx': torch.from_numpy(cell_idx).long().to(device),
        'scene_idx': torch.from_numpy(np.asarray(cat_dict['scene_idx'], dtype=np.int64)).long().to(device),
        'weather_idx': torch.from_numpy(np.asarray(cat_dict['weather_idx'], dtype=np.int64)).long().to(device),
        'hour_idx': torch.from_numpy(np.asarray(cat_dict['hour_idx'], dtype=np.int64)).long().to(device),
        'dow_idx': torch.from_numpy(np.asarray(cat_dict['dow_idx'], dtype=np.int64)).long().to(device),
    }
    X_tensor = torch.from_numpy(np.asarray(X_cont, dtype=np.float32)).float().to(device)

    model.eval()
    with torch.no_grad():
        pred_std = model(X_tensor, cat).cpu().numpy()

    pred_raw = y_scaler.inverse_transform(pred_std)
    pred_raw = postprocess_predictions(pred_raw)

    # Reshape to hourly [Nx24, 4] for MAPEAUC
    Y_hourly = Y_raw.reshape(-1, 4)
    pred_hourly = pred_raw.reshape(-1, 4)
    mask_hourly = Y_mask.reshape(-1, 4)

    # Only evaluate on hours where ALL 4 KPIs are valid
    valid_rows = np.isfinite(Y_hourly).all(axis=1)
    Y_eval = Y_hourly[valid_rows]
    pred_eval = pred_hourly[valid_rows]

    mapeauc, details = compute_mapeauc(Y_eval, pred_eval)

    return {
        'r02': details['ratios'].get(0.2, float('nan')),
        'r03': details['ratios'].get(0.3, float('nan')),
        'r04': details['ratios'].get(0.4, float('nan')),
        'r05': details['ratios'].get(0.5, float('nan')),
        'mapeauc': mapeauc,
        'score': 5000.0 * mapeauc,
        'valid_hours': int(details.get('n_final', 0)),
    }


# ============================================================================
# Dual-mode validation
# ============================================================================
def validate_dual_mode(model, X_cont, Y_raw, Y_mask, cat_dict, y_scaler,
                       device='cpu'):
    """Run both normal-cell and forced-unknown-cell validation.

    The two modes use IDENTICAL model weights, samples, continuous features,
    labels, and masks. The ONLY difference is cell_idx:
      - normal:          use actual cell indices (map unseen -> 0)
      - forced_unknown:  all cell indices forced to 0

    Args:
      model: TabularResNet
      X_cont: [N, 24, 71] float64 standardized continuous features
      Y_raw:  [N, 96] float64 unstandardized targets (NaN preserved)
      Y_mask: [N, 96] bool
      cat_dict: dict with cell_idx, scene_idx, weather_idx, hour_idx, dow_idx
      y_scaler: MaskedTargetScaler
      device: torch device string

    Returns:
      dict with keys:
        'normal':           result dict from _validate_one_mode
        'forced_unknown':   result dict from _validate_one_mode
        'primary_metric':   'forced-unknown-cell MAPEAUC'
        'primary_mapeauc':  float
    """
    import torch

    if isinstance(device, str):
        device = torch.device(device)

    normal_result = _validate_one_mode(
        model, X_cont, Y_raw, Y_mask, cat_dict, y_scaler,
        cell_mode='normal', device=device
    )

    forced_result = _validate_one_mode(
        model, X_cont, Y_raw, Y_mask, cat_dict, y_scaler,
        cell_mode='forced_unknown', device=device
    )

    # Print results
    def _print_section(title, r):
        print(f'\n  [{title}]')
        print(f'    R0.2       = {r["r02"]:.6f}')
        print(f'    R0.3       = {r["r03"]:.6f}')
        print(f'    R0.4       = {r["r04"]:.6f}')
        print(f'    R0.5       = {r["r05"]:.6f}')
        print(f'    MAPEAUC    = {r["mapeauc"]:.6f}')
        print(f'    Score      = {r["score"]:.2f}')
        print(f'    Valid hrs  = {r["valid_hours"]}')

    print('\n  --- Validation ---')
    _print_section('normal-cell', normal_result)
    _print_section('forced-unknown-cell', forced_result)
    print(f'\n  [selection]')
    print(f'    primary_metric = forced-unknown-cell MAPEAUC')
    print(f'    primary_mapeauc = {forced_result["mapeauc"]:.6f}')

    return {
        'normal': normal_result,
        'forced_unknown': forced_result,
        'primary_metric': 'forced-unknown-cell MAPEAUC',
        'primary_mapeauc': forced_result['mapeauc'],
    }

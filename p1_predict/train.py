"""训练入口：串联数据→特征→训练→集成→导出全流程

Usage:
    python p1_predict/train.py              # full training
    python p1_predict/train.py --quick      # reduced data + fast hyperparameter search
    python p1_predict/train.py --max-samples=500  # limit sample count

Output (saved to p1_predict/Model/):
    - ridge_W.npy          Ridge weight matrix [D_total, 96]
    - mlp_W1.npy, mlp_b1.npy, mlp_W2.npy, mlp_b2.npy   MLP weights
    - alpha.npy            Ensemble weight (scalar)
    - scaler_mu.npy, scaler_sigma.npy      X standardization params [1, D_total]
    - target_mu.npy, target_sigma.npy      Y standardization params [1, 96]
    - vocab_weather.json, vocab_scene.json  Vocabulary mappings
"""

import numpy as np
import os
import sys
import json
import time

# ---------------------------------------------------------------------------
# Import sub-modules
# ---------------------------------------------------------------------------
from data_pipeline import (
    load_train_data, fill_nil, load_parameter, load_weather,
    build_sliding_windows
)
from feature_engineering import (
    build_global_vocabs, build_features_for_sample,
    parse_time_to_absolute_hour, StandardScaler
)
from ridge_model import train_ridge, save_ridge_weights
from mlp_model import MLP, search_mlp_hyperparams
from ensemble import search_alpha
from evaluation import compute_mapeauc

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_date_from_time(time_str):
    """Convert '2024/7/20 12:00' to '20240720'."""
    parts = time_str.strip().split(' ')
    date_parts = parts[0].split('/')
    return (f'{int(date_parts[0]):04d}'
            f'{int(date_parts[1]):02d}'
            f'{int(date_parts[2]):02d}')


def _print_header(text):
    print(f'\n{"=" * 60}')
    print(f'  {text}')
    print(f'{"=" * 60}')


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    t_total_start = time.time()

    # ------------------------------------------------------------------
    # Parse command-line flags
    # ------------------------------------------------------------------
    quick_mode = '--quick' in sys.argv
    max_samples = None
    for arg in sys.argv[1:]:
        if arg.startswith('--max-samples='):
            max_samples = int(arg.split('=')[1])

    if quick_mode:
        if max_samples is None:
            max_samples = 200
        print('=' * 60)
        print('  *** QUICK MODE ***')
        print(f'  max_samples={max_samples}, reduced MLP grid')
        print('=' * 60)

    _print_header('题目1 训练管线')

    # ==================================================================
    # Step 1: Load data
    # ==================================================================
    _print_header('Step 1: Loading data')
    t0 = time.time()

    raw_data = load_train_data()
    filled = fill_nil(raw_data)
    params = load_parameter()
    weather = load_weather()

    # Safety: verify no NaN remain after fill_nil
    nan_cells = 0
    for cell_name, data in filled.items():
        if np.any(np.isnan(data['kpis'])):
            nan_cells += 1
    if nan_cells > 0:
        print(f'  WARNING: {nan_cells} cells still have NaN after fill_nil — '
              f'will skip windows with NaN targets')
    else:
        print(f'  All cells clean (no remaining NaN)')

    print(f'  Load time: {time.time() - t0:.1f}s')

    # ==================================================================
    # Step 2: Build and save vocabularies
    # ==================================================================
    _print_header('Step 2: Building vocabularies')
    weather_vocab, scene_vocab = build_global_vocabs(params, weather)

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, 'vocab_weather.json'), 'w', encoding='utf-8') as f:
        json.dump(weather_vocab, f, ensure_ascii=False, indent=2)
    with open(os.path.join(MODEL_DIR, 'vocab_scene.json'), 'w', encoding='utf-8') as f:
        json.dump(scene_vocab, f, ensure_ascii=False, indent=2)

    n_weather_types = len(weather_vocab)
    n_scene_types = len(scene_vocab)
    print(f'  Weather types: {n_weather_types}')
    print(f'  Scene types:   {n_scene_types}')

    # ==================================================================
    # Step 3: Generate sliding window samples
    # ==================================================================
    _print_header('Step 3: Generating sliding window samples')
    t0 = time.time()

    samples = build_sliding_windows(filled)

    if len(samples) == 0:
        print('  ERROR: No samples generated. Check data integrity.')
        sys.exit(1)

    # Uniform subsampling if requested
    if max_samples is not None and len(samples) > max_samples:
        indices = np.linspace(0, len(samples) - 1, max_samples, dtype=int)
        samples = [samples[i] for i in indices]
        print(f'  Subsampled to {len(samples)} samples (uniformly spaced)')

    print(f'  Sample generation time: {time.time() - t0:.1f}s')

    # ==================================================================
    # Step 4: Build features for each sample
    # ==================================================================
    _print_header('Step 4: Building features')

    # -- 4a. Determine feature dimension from the first sample --------------
    first = samples[0]
    cell_data_0 = filled[first['cell']]
    input_start_0 = cell_data_0['times'][first['start_idx']]
    pred_start_0 = cell_data_0['times'][first['start_idx'] + 336]

    abs_hour_0 = parse_time_to_absolute_hour(input_start_0)
    weather_date_0 = extract_date_from_time(pred_start_0)

    X_probe = build_features_for_sample(
        first['X'], first['cell'], params, weather,
        weather_vocab, scene_vocab, abs_hour_0, weather_date_0
    )  # [24, D_per_hour]

    D_per_hour = X_probe.shape[1]          # features per prediction hour
    D_total = 24 * D_per_hour              # flattened for MIMO model input
    K = 24 * 4                              # output dimension (24h × 4 KPI)
    print(f'  Features per hour: {D_per_hour}')
    print(f'  Total per sample:  {D_total} (= 24 × {D_per_hour})')
    print(f'  Output dimension:  {K} (= 24h × 4 KPI)')

    # -- 4b. Loop over all samples ------------------------------------------
    X_list = []
    Y_list = []
    pred_times = []      # absolute hour of first prediction timestep
    cells_seen = set()

    report_interval = max(1, len(samples) // 10)
    t_feat = time.time()

    for i, sample in enumerate(samples):
        cell = sample['cell']
        kpi_hist = sample['X']          # [336, 4]
        cell_data = filled[cell]

        # Derive time context from the filled cell data
        input_start_time = cell_data['times'][sample['start_idx']]         # first input hour
        pred_start_time = cell_data['times'][sample['start_idx'] + 336]   # first prediction hour

        start_hour_abs = parse_time_to_absolute_hour(input_start_time)
        weather_date_str = extract_date_from_time(pred_start_time)

        # Build per-hour features [24, D_per_hour]
        X_24h = build_features_for_sample(
            kpi_hist, cell, params, weather,
            weather_vocab, scene_vocab,
            start_hour_abs, weather_date_str
        )

        # Flatten for MIMO model: sample → one data point
        X_flat = X_24h.reshape(-1).astype(np.float64)        # [D_total]
        Y_flat = sample['Y'].reshape(-1).astype(np.float64)  # [K = 96]

        # NaN guard on features (should never happen, but be safe)
        if np.any(np.isnan(X_flat)) or np.any(np.isnan(Y_flat)):
            continue

        X_list.append(X_flat)
        Y_list.append(Y_flat)
        pred_times.append(parse_time_to_absolute_hour(pred_start_time))
        cells_seen.add(cell)

        # Progress
        if (i + 1) % report_interval == 0 or i == len(samples) - 1:
            elapsed = time.time() - t_feat
            rate = (i + 1) / elapsed if elapsed > 0 else 0.0
            print(f'  [{i+1:5d}/{len(samples)}]  '
                  f'{rate:6.1f} samples/s  '
                  f'{len(cells_seen)} cells seen')

    # Stack into dense arrays
    X_all = np.stack(X_list, axis=0).astype(np.float64)   # [N_valid, D_total]
    Y_all = np.stack(Y_list, axis=0).astype(np.float64)   # [N_valid, K]
    pred_times = np.array(pred_times, dtype=np.float64)

    N_valid = X_all.shape[0]
    print(f'\n  Valid samples: {N_valid} (discarded {len(samples) - N_valid} with NaN)')
    print(f'  X_all shape:   {X_all.shape}  ({X_all.nbytes / 1024**2:.1f} MiB)')
    print(f'  Y_all shape:   {Y_all.shape}  ({Y_all.nbytes / 1024**2:.1f} MiB)')
    print(f'  Unique cells:  {len(cells_seen)}')
    print(f'  Feature time:  {time.time() - t_feat:.1f}s')

    if N_valid == 0:
        print('  ERROR: No valid samples after NaN filtering.')
        sys.exit(1)

    # ==================================================================
    # Step 5: Chronological train / validation split
    # ==================================================================
    _print_header('Step 5: Train / Validation split')

    # Sort all samples by prediction start time to avoid leakage
    sort_idx = np.argsort(pred_times)
    X_all = X_all[sort_idx]
    Y_all = Y_all[sort_idx]
    pred_times = pred_times[sort_idx]

    N = X_all.shape[0]
    split_idx = int(N * 0.8)

    X_train_raw = X_all[:split_idx]
    Y_train_raw = Y_all[:split_idx]
    X_val_raw = X_all[split_idx:]
    Y_val_raw = Y_all[split_idx:]

    print(f'  Train: {X_train_raw.shape[0]} samples')
    print(f'  Val:   {X_val_raw.shape[0]} samples')
    if len(pred_times) > 0:
        print(f'  Train pred-time range: '
              f'{pred_times[0]:.0f} .. {pred_times[max(0, split_idx - 1)]:.0f}')
        print(f'  Val pred-time range:   '
              f'{pred_times[split_idx]:.0f} .. {pred_times[-1]:.0f}')

    # ==================================================================
    # Step 6: Standardize
    # ==================================================================
    _print_header('Step 6: Standardizing (Z-score)')

    x_scaler = StandardScaler()
    x_scaler.fit(X_train_raw)
    X_train = x_scaler.transform(X_train_raw)
    X_val = x_scaler.transform(X_val_raw)

    y_scaler = StandardScaler()
    y_scaler.fit(Y_train_raw)
    Y_train = y_scaler.transform(Y_train_raw)
    Y_val = y_scaler.transform(Y_val_raw)

    print(f'  X_scaler: mu ∈ [{x_scaler.mu.min():.4f}, {x_scaler.mu.max():.4f}], '
          f'sigma ∈ [{x_scaler.sigma.min():.4f}, {x_scaler.sigma.max():.4f}]')
    print(f'  Y_scaler: mu ∈ [{y_scaler.mu.min():.4f}, {y_scaler.mu.max():.4f}], '
          f'sigma ∈ [{y_scaler.sigma.min():.4f}, {y_scaler.sigma.max():.4f}]')

    # ==================================================================
    # Step 7: Train Ridge regression
    # ==================================================================
    _print_header('Step 7: Training Ridge')
    t0 = time.time()

    W_ridge, best_lambda = train_ridge(X_train, Y_train, X_val, Y_val)
    save_ridge_weights(W_ridge, os.path.join(MODEL_DIR, 'ridge_W.npy'))

    # Quick sanity: per-output weight magnitudes
    w_norms = np.linalg.norm(W_ridge, axis=0)  # [K]
    print(f'  Ridge weight norm: mean={w_norms.mean():.4f}, '
          f'min={w_norms.min():.4f}, max={w_norms.max():.4f}')
    print(f'  Ridge training time: {time.time() - t0:.1f}s')

    # ==================================================================
    # Step 8: Train MLP
    # ==================================================================
    _print_header('Step 8: Training MLP')
    t0 = time.time()

    if quick_mode:
        hidden_sizes = [64]
        lrs = [0.01]
    else:
        hidden_sizes = [64, 128, 256]
        lrs = [0.01, 0.005]

    best_mlp, best_config = search_mlp_hyperparams(
        X_train, Y_train, X_val, Y_val,
        hidden_sizes=hidden_sizes, lrs=lrs
    )
    best_mlp.save_weights(MODEL_DIR)
    H_best, lr_best = best_config
    print(f'  MLP architecture: D={D_total} → H={H_best} → K={K}')
    print(f'  MLP training time: {time.time() - t0:.1f}s')

    # ==================================================================
    # Step 9: Ensemble weight search
    # ==================================================================
    _print_header('Step 9: Ensemble (α-search)')

    # Predictions on validation set (in standardized space)
    ridge_val_pred = X_val @ W_ridge          # [N_val, K]
    mlp_val_pred = best_mlp.forward(X_val)    # [N_val, K]

    best_alpha = search_alpha(ridge_val_pred, mlp_val_pred, Y_val)
    np.save(os.path.join(MODEL_DIR, 'alpha.npy'),
            np.array(best_alpha, dtype=np.float64))

    # ==================================================================
    # Step 10: Evaluate on validation set (original KPI space)
    # ==================================================================
    _print_header('Step 10: Validation Evaluation')

    # Ensemble prediction (still standardized)
    ensemble_val_pred_std = (best_alpha * ridge_val_pred +
                             (1.0 - best_alpha) * mlp_val_pred)

    # Reverse standardization to original KPI space
    Y_val_pred = y_scaler.inverse_transform(ensemble_val_pred_std)  # [N_val, K]

    # Reshape from per-sample [N_val, 96] to per-hour [N_val*24, 4]
    Y_true_hourly = Y_val_raw.reshape(-1, 4)    # [N_val*24, 4] — ground truth
    Y_pred_hourly = Y_val_pred.reshape(-1, 4)   # [N_val*24, 4] — predictions

    mapeauc, details = compute_mapeauc(Y_true_hourly, Y_pred_hourly)

    # Also compute per-model scores for reference
    ridge_pred_raw = y_scaler.inverse_transform(ridge_val_pred).reshape(-1, 4)
    mlp_pred_raw = y_scaler.inverse_transform(mlp_val_pred).reshape(-1, 4)
    ridge_mapeauc, _ = compute_mapeauc(Y_true_hourly, ridge_pred_raw)
    mlp_mapeauc, _ = compute_mapeauc(Y_true_hourly, mlp_pred_raw)

    print(f'\n  {"Model":<20} {"MAPEAUC":>10} {"Score":>10}')
    print(f'  {"-"*40}')
    print(f'  {"Ridge only":<20} {ridge_mapeauc:>10.6f} '
          f'{max(100.0, 5000.0 * ridge_mapeauc):>10.2f}')
    print(f'  {"MLP only":<20} {mlp_mapeauc:>10.6f} '
          f'{max(100.0, 5000.0 * mlp_mapeauc):>10.2f}')
    print(f'  {"Ensemble":<20} {mapeauc:>10.6f} '
          f'{details["score"]:>10.2f}')
    print(f'\n  MAPE mean:   {details["mape_mean"]:.4f}')
    print(f'  MAPE median: {details["mape_median"]:.4f}')

    for t_str in ['0.2', '0.3', '0.4', '0.5']:
        t_val = float(t_str)
        if t_val in details['ratios']:
            print(f'  R_{t_str}:       {details["ratios"][t_val]:.4f}')
    print(f'  Valid hours: {details["n_final"]} '
          f'(after NIL={details["n_before_filter"] - details["n_after_nil_filter"]} '
          f'+ low-value={details["n_after_nil_filter"] - details["n_final"]})')

    # ==================================================================
    # Step 11: Save scalers
    # ==================================================================
    _print_header('Step 11: Saving scalers')

    x_scaler.save(
        os.path.join(MODEL_DIR, 'scaler_mu.npy'),
        os.path.join(MODEL_DIR, 'scaler_sigma.npy')
    )
    y_scaler.save(
        os.path.join(MODEL_DIR, 'target_mu.npy'),
        os.path.join(MODEL_DIR, 'target_sigma.npy')
    )
    print(f'  X scaler → scaler_mu.npy + scaler_sigma.npy')
    print(f'  Y scaler → target_mu.npy + target_sigma.npy')

    # ==================================================================
    # Step 12: Final summary
    # ==================================================================
    _print_header('训练完成')

    total_time = time.time() - t_total_start
    print(f'  总用时:              {total_time:.1f}s ({total_time/60:.1f} min)')
    print(f'  训练样本数:          {X_train_raw.shape[0]}')
    print(f'  验证样本数:          {X_val_raw.shape[0]}')
    print(f'  特征维度:            {D_total} (= 24 × {D_per_hour})')
    print(f'  Ridge 最优 λ:        {best_lambda}')
    print(f'  MLP 最优:            H={H_best}, lr={lr_best}')
    print(f'  集成 α (Ridge权重):  {best_alpha:.4f}')
    print(f'  验证 MAPEAUC:        {mapeauc:.6f}')
    print(f'  验证 Score:          {details["score"]:.2f}')

    # List all saved files
    print(f'\n  模型文件 ({MODEL_DIR}/):')
    saved = sorted(os.listdir(MODEL_DIR))
    for fn in saved:
        fpath = os.path.join(MODEL_DIR, fn)
        size_bytes = os.path.getsize(fpath)
        if size_bytes >= 1024**2:
            size_str = f'{size_bytes / 1024**2:.2f} MiB'
        elif size_bytes >= 1024:
            size_str = f'{size_bytes / 1024:.1f} KiB'
        else:
            size_str = f'{size_bytes} B'
        print(f'    {fn:<30s} {size_str:>12s}')

    return mapeauc


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    main()

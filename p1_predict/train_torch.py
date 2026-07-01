"""PyTorch+GPU 训练管线 — TabularResNet for AI traffic prediction.

Usage:
  python p1_predict/train_torch.py                 # default training
  python p1_predict/train_torch.py --seed=2026     # fixed-seed training
  python p1_predict/train_torch.py --grid           # grid search over hyperparams
  python p1_predict/train_torch.py --quick           # fast test with reduced data

Output (saved to p1_predict/model/):
  - All .npy weights for NumPy inference
  - vocab_*.json
  - model_meta.json
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import os
import sys
import json
import time
import random

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from data_pipeline import (
    load_train_data, load_parameter, load_weather,
    build_masked_training_windows
)
from feature_engineering_v2 import (
    build_global_vocabs_v2, build_features_for_sample_v2,
    parse_time_to_absolute_hour, extract_date_from_time,
    StandardScaler, is_holiday_or_weekend
)
from model_torch import TabularResNet, export_weights
from evaluation import compute_mapeauc
from validation_protocol import (
    split_by_prediction_date, build_train_only_vocabs, validate_dual_mode
)

# ============================================================================
# Reproducibility
# ============================================================================
SEED = 2026


def set_seed(seed: int, verbose: bool = True) -> None:
    """Set all random seeds and configure CUDA for deterministic behaviour.

    Args:
      seed: integer seed for all random number generators.
      verbose: print seed configuration to stdout.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Note: torch.use_deterministic_algorithms(True) is deliberately NOT set
    # because some CUDA ops (e.g. index_select backward) warn under it and
    # the current model does not require bitwise-deterministic gradients.

    if verbose:
        print(f"[seed] seed={seed}")
        print(f"[seed] random, numpy, torch, torch.cuda all seeded")
        print(f"[seed] cudnn.deterministic={torch.backends.cudnn.deterministic}")
        print(f"[seed] cudnn.benchmark={torch.backends.cudnn.benchmark}")


def print_environment() -> None:
    """Print runtime environment info (versions, device)."""
    print(f"[env] Python:     {sys.version.split()[0]}")
    print(f"[env] PyTorch:    {torch.__version__}")
    print(f"[env] NumPy:      {np.__version__}")
    if torch.cuda.is_available():
        print(f"[env] CUDA:       {torch.version.cuda}")
        print(f"[env] cuDNN:      {torch.backends.cudnn.version()}")
        print(f"[env] Device:     {torch.cuda.get_device_name(0)}")
        print(f"[env] VRAM:       {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print(f"[env] CUDA:       not available")

# Paths
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')

# Device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================================
# Dataset
# ============================================================================
class MaskedTargetScaler:
    """Per-output Z-score statistics fitted only on observed training labels."""

    def __init__(self, eps=1e-8):
        self.mu = None
        self.sigma = None
        self.valid_counts = None
        self.eps = eps

    def fit(self, values, mask):
        values = np.asarray(values, dtype=np.float64)
        mask = np.asarray(mask, dtype=bool)
        if values.ndim != 2 or values.shape != mask.shape:
            raise ValueError(f'values/mask must share [N,D] shape, got '
                             f'{values.shape} and {mask.shape}')
        if np.any(mask & ~np.isfinite(values)):
            raise ValueError('mask marks non-finite targets as observed')

        counts = mask.sum(axis=0).astype(np.int64)
        missing_dimensions = np.flatnonzero(counts == 0)
        if len(missing_dimensions):
            raise ValueError(f'target dimensions without valid labels: '
                             f'{missing_dimensions.tolist()}')

        safe = np.where(mask, values, 0.0)
        mu = safe.sum(axis=0) / counts
        centered = np.where(mask, values - mu, 0.0)
        sigma = np.sqrt((centered * centered).sum(axis=0) / counts)
        sigma[sigma < self.eps] = 1.0

        self.mu = mu.reshape(1, -1)
        self.sigma = sigma.reshape(1, -1)
        self.valid_counts = counts
        return self

    def transform(self, values, mask=None):
        if self.mu is None:
            raise RuntimeError('scaler is not fitted')
        values = np.asarray(values, dtype=np.float64)
        if mask is None:
            mask = np.isfinite(values)
        mask = np.asarray(mask, dtype=bool)
        safe = np.where(mask, values, self.mu)
        return (safe - self.mu) / self.sigma

    def inverse_transform(self, values):
        return np.asarray(values) * self.sigma + self.mu

    def save(self, mu_path, sigma_path):
        np.save(mu_path, self.mu)
        np.save(sigma_path, self.sigma)


def masked_smooth_l1_loss(prediction, target, mask, beta=1.0):
    """SmoothL1 averaged over valid elements; an all-missing batch returns 0."""
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError('prediction, target, and mask must have identical shapes')
    mask_float = mask.to(dtype=prediction.dtype)
    valid_count = mask_float.sum()
    if valid_count.item() == 0:
        return prediction.sum() * 0.0
    element_loss = F.smooth_l1_loss(
        prediction, target, reduction='none', beta=beta
    )
    return (element_loss * mask_float).sum() / valid_count


class TrafficDataset(Dataset):
    """PyTorch Dataset for traffic prediction samples."""

    def __init__(self, X_cont, Y, Y_mask, cell_idx, scene_idx, weather_idx,
                 hour_idx, dow_idx):
        """
        Args:
          X_cont: [N, 24, 71] float64 — standardized continuous features
          Y: [N, 96] float64 — standardized targets
          cell_idx: [N] int64
          scene_idx: [N] int64
          weather_idx: [N] int64
          hour_idx: [N, 24] int64
          dow_idx: [N, 24] int64
        """
        self.X_cont = X_cont
        self.Y = Y
        self.Y_mask = Y_mask
        self.cell_idx = cell_idx
        self.scene_idx = scene_idx
        self.weather_idx = weather_idx
        self.hour_idx = hour_idx
        self.dow_idx = dow_idx

    def __len__(self):
        return self.X_cont.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X_cont[idx]).float(),
            torch.tensor(self.cell_idx[idx], dtype=torch.long),
            torch.tensor(self.scene_idx[idx], dtype=torch.long),
            torch.tensor(self.weather_idx[idx], dtype=torch.long),
            torch.from_numpy(self.hour_idx[idx]).long(),
            torch.from_numpy(self.dow_idx[idx]).long(),
            torch.from_numpy(self.Y[idx]).float(),
            torch.from_numpy(self.Y_mask[idx]).bool(),
        )


def collate_batch(batch):
    """Collate function for TrafficDataset."""
    (X_cont_list, cell_list, scene_list, weather_list, hour_list, dow_list,
     y_list, mask_list) = zip(*batch)
    return (
        torch.stack(X_cont_list),                     # [B, 24, 71]
        torch.stack(cell_list),                        # [B]
        torch.stack(scene_list),                       # [B]
        torch.stack(weather_list),                     # [B]
        torch.stack(hour_list),                        # [B, 24]
        torch.stack(dow_list),                         # [B, 24]
        torch.stack(y_list),                           # [B, 96]
        torch.stack(mask_list),                        # [B, 96]
    )


# ============================================================================
# Training loop
# ============================================================================
def train_model(model, train_loader, val_X_cont, val_cat_dict, y_scaler,
                Y_val_raw, Y_val_mask, device=None,
                epochs=500, lr=1e-3, weight_decay=1e-4,
                early_stop_patience=30, verbose=True):
    """Train model with dual-mode validation and forced-unknown-cell early stopping.

    Each epoch runs both normal-cell and forced-unknown-cell validation.
    Early stopping and best checkpoint are driven by forced-unknown MAPEAUC.
    Normal-cell MAPEAUC is recorded for diagnostics only.

    Args:
      model: TabularResNet
      train_loader: DataLoader for training set
      val_X_cont: [N_val, 24, 71] float64 standardized continuous features
      val_cat_dict: dict of np arrays (cell_idx, scene_idx, weather_idx, hour_idx, dow_idx)
      y_scaler: MaskedTargetScaler for target inverse transform
      Y_val_raw: [N_val, 96] unstandardized ground truth (NaN preserved)
      Y_val_mask: [N_val, 96] bool validity mask
      device: torch device
      early_stop_patience: epochs without forced-unknown MAPEAUC improvement

    Returns:
      best_unknown_mapeauc, best_normal_mapeauc_at_best_unknown_epoch, best_epoch
    """
    if device is None:
        device = DEVICE

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    best_unknown_mapeauc = -1.0
    best_normal_at_best = -1.0
    best_epoch = 0
    patience_counter = 0
    best_state_dict = None

    for epoch in range(epochs):
        # ---- Train ----
        model.train()
        total_loss = 0.0
        n_batches = 0

        for (Xb_cont, cell_b, scene_b, weather_b, hour_b, dow_b,
             Yb, Yb_mask) in train_loader:
            Xb_cont = Xb_cont.to(device)
            Yb = Yb.to(device)
            Yb_mask = Yb_mask.to(device)

            cat = {
                'cell_idx': cell_b.to(device),
                'scene_idx': scene_b.to(device),
                'weather_idx': weather_b.to(device),
                'hour_idx': hour_b.to(device),
                'dow_idx': dow_b.to(device),
            }

            optimizer.zero_grad()
            pred = model(Xb_cont, cat)
            loss = masked_smooth_l1_loss(pred, Yb, Yb_mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)

        # ---- Dual-mode validation ----
        val_result = validate_dual_mode(
            model, val_X_cont, Y_val_raw, Y_val_mask, val_cat_dict, y_scaler,
            device=device
        )
        unknown_mapeauc = val_result['forced_unknown']['mapeauc']
        normal_mapeauc = val_result['normal']['mapeauc']

        # ---- Early stopping (primary = forced-unknown MAPEAUC) ----
        if unknown_mapeauc > best_unknown_mapeauc:
            best_unknown_mapeauc = unknown_mapeauc
            best_normal_at_best = normal_mapeauc
            best_epoch = epoch
            patience_counter = 0
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if verbose and (epoch % 20 == 0 or epoch == epochs - 1):
            print(f"  Epoch {epoch:4d}/{epochs}  loss={avg_loss:.6f}  "
                  f"unknown_mapeauc={unknown_mapeauc:.6f}  "
                  f"normal_mapeauc={normal_mapeauc:.6f}  "
                  f"best_unknown={best_unknown_mapeauc:.6f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}  "
                  f"patience={patience_counter}/{early_stop_patience}")

        if patience_counter >= early_stop_patience:
            if verbose:
                print(f"  Early stop @ epoch {epoch}, restoring best (epoch {best_epoch})")
            break

    # Restore best weights
    model.load_state_dict(best_state_dict)
    return best_unknown_mapeauc, best_normal_at_best, best_epoch


# ============================================================================
# Main pipeline
# ============================================================================
def main():
    t_total = time.time()

    # Parse args
    grid_mode = '--grid' in sys.argv
    quick_mode = '--quick' in sys.argv
    seed = SEED  # default
    max_samples = None
    for arg in sys.argv[1:]:
        if arg.startswith('--seed='):
            seed = int(arg.split('=')[1])
        elif arg.startswith('--max-samples='):
            max_samples = int(arg.split('=')[1])

    # Set seeds and print environment BEFORE any random operations
    set_seed(seed)
    print_environment()
    print(f"Device: {DEVICE}")

    if quick_mode:
        if max_samples is None:
            max_samples = 500
        print("=== QUICK MODE ===")

    # ================================================================
    # Step 1: Load data (reuse v1 pipeline)
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 1: Loading data")
    print("=" * 60)
    t0 = time.time()

    raw_data = load_train_data()
    params = load_parameter()
    weather = load_weather()
    print(f"  Load time: {time.time() - t0:.1f}s")

    # ================================================================
    # Step 2: Sliding windows (must come before split to get pred_times)
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 2: Generating sliding window samples")
    print("=" * 60)
    t0 = time.time()

    samples = build_masked_training_windows(raw_data)
    print(f"  {len(samples)} raw samples")

    if max_samples is not None and len(samples) > max_samples:
        indices = np.linspace(0, len(samples) - 1, max_samples, dtype=int)
        samples = [samples[i] for i in indices]
        print(f"  Subsampled to {len(samples)} samples")

    # ================================================================
    # Step 3: Split by prediction date
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 3: Train / Validation split by prediction date")
    print("=" * 60)

    # Extract prediction timestamps from samples (first pred hour = index 336)
    pred_times = np.array(
        [parse_time_to_absolute_hour(s['times'][336]) for s in samples],
        dtype=np.float64
    )

    train_indices, val_indices = split_by_prediction_date(pred_times)

    train_samples = [samples[i] for i in train_indices]
    val_samples = [samples[i] for i in val_indices]

    # ================================================================
    # Step 4: Vocabularies from TRAINING data only
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 4: Building vocabularies (training cells only)")
    print("=" * 60)

    train_cell_names = sorted(set(s['cell'] for s in train_samples))
    cell_vocab, weather_vocab, scene_vocab = build_train_only_vocabs(
        train_cell_names, params, weather
    )
    print(f"  Cells: {len(cell_vocab)} (train only + UNKNOWN), "
          f"Weather types: {len(weather_vocab)}, Scenes: {len(scene_vocab)}")

    # Save vocabs
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, 'vocab_cell.json'), 'w', encoding='utf-8') as f:
        json.dump(cell_vocab, f, ensure_ascii=False, indent=2)
    with open(os.path.join(MODEL_DIR, 'vocab_weather.json'), 'w', encoding='utf-8') as f:
        json.dump(weather_vocab, f, ensure_ascii=False, indent=2)
    with open(os.path.join(MODEL_DIR, 'vocab_scene.json'), 'w', encoding='utf-8') as f:
        json.dump(scene_vocab, f, ensure_ascii=False, indent=2)

    # ================================================================
    # Step 5: Build v2 features (ALL samples, using train-only vocabs)
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 5: Building v2 features")
    print("=" * 60)
    t0 = time.time()

    cont_list = []
    cell_idx_list = []
    scene_idx_list = []
    weather_idx_list = []
    hour_idx_list = []
    dow_idx_list = []
    Y_list = []
    Y_mask_list = []
    cells_seen = set()

    for i, sample in enumerate(samples):
        cell = sample['cell']
        kpi_hist = sample['X']  # [336, 4]

        input_start_time = sample['times'][0]
        pred_start_time = sample['times'][336]

        start_hour_abs = parse_time_to_absolute_hour(input_start_time)
        weather_date_str = extract_date_from_time(pred_start_time)

        cont_24h, cat_dict = build_features_for_sample_v2(
            kpi_hist, cell, params, weather,
            cell_vocab, weather_vocab, scene_vocab,
            start_hour_abs, weather_date_str
        )

        Y_flat = sample['target_raw'].reshape(-1).astype(np.float64)
        Y_mask_flat = sample['target_mask'].reshape(-1).astype(bool)

        # Features must be finite. Raw target NIL values are intentionally kept.
        if not np.all(np.isfinite(cont_24h)):
            continue

        cont_list.append(cont_24h)
        cell_idx_list.append(cat_dict['cell_idx'])
        scene_idx_list.append(cat_dict['scene_idx'])
        weather_idx_list.append(cat_dict['weather_idx'])
        hour_idx_list.append(cat_dict['hour_idx'])
        dow_idx_list.append(cat_dict['dow_idx'])
        Y_list.append(Y_flat)
        Y_mask_list.append(Y_mask_flat)
        cells_seen.add(cell)

        if (i + 1) % max(1, len(samples) // 5) == 0:
            print(f"  [{i+1}/{len(samples)}] {len(cells_seen)} cells seen, "
                  f"{(time.time() - t0) / (i+1) * 1000:.1f} ms/sample")

    # Stack to arrays
    X_cont_all = np.array(cont_list, dtype=np.float64)        # [N, 24, 71]
    Y_all = np.array(Y_list, dtype=np.float64)                 # [N, 96], NaN retained
    Y_mask_all = np.array(Y_mask_list, dtype=bool)             # [N, 96]
    cell_idx_all = np.array(cell_idx_list, dtype=np.int64)     # [N]
    scene_idx_all = np.array(scene_idx_list, dtype=np.int64)   # [N]
    weather_idx_all = np.array(weather_idx_list, dtype=np.int64)  # [N]
    hour_idx_all = np.array(hour_idx_list, dtype=np.int64)     # [N, 24]
    dow_idx_all = np.array(dow_idx_list, dtype=np.int64)       # [N, 24]

    N = X_cont_all.shape[0]
    print(f"\n  Valid samples: {N}")
    print(f"  X_cont shape: {X_cont_all.shape} ({X_cont_all.nbytes / 1024**2:.1f} MiB)")
    print(f"  Y shape:      {Y_all.shape} ({Y_all.nbytes / 1024**2:.1f} MiB)")
    print(f"  Observed targets: {Y_mask_all.sum()}/{Y_mask_all.size}")
    print(f"  Unique cells: {len(cells_seen)}")
    print(f"  Feature time: {time.time() - t0:.1f}s")

    if N == 0:
        print("  ERROR: No valid samples.")
        sys.exit(1)

    # ================================================================
    # Step 6: Apply date-based train/val split to features
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 6: Applying train/val split to features")
    print("=" * 60)

    # Build feature indices that match the sample order
    # (samples and features are in the same order; non-finite features were skipped)
    assert len(samples) == len(train_indices) + len(val_indices), \
        f'Sample count mismatch: {len(samples)} != {len(train_indices) + len(val_indices)}'

    # Create a map from sample index → feature index
    if N != len(samples):
        print(f"  ERROR: Feature count ({N}) != sample count ({len(samples)}).")
        print(f"  Some samples produced non-finite features — this should not happen")
        print(f"  after Stage 1-2 cleanup. Check feature engineering code.")
        sys.exit(1)

    # Train features
    X_cont_train = X_cont_all[train_indices]
    Y_train = Y_all[train_indices]
    Y_mask_train = Y_mask_all[train_indices]
    cell_train = cell_idx_all[train_indices]
    scene_train = scene_idx_all[train_indices]
    weather_train = weather_idx_all[train_indices]
    hour_train = hour_idx_all[train_indices]
    dow_train = dow_idx_all[train_indices]

    # Val features
    X_cont_val = X_cont_all[val_indices]
    Y_val = Y_all[val_indices]
    Y_mask_val = Y_mask_all[val_indices]
    cell_val = cell_idx_all[val_indices]
    scene_val = scene_idx_all[val_indices]
    weather_val = weather_idx_all[val_indices]
    hour_val = hour_idx_all[val_indices]
    dow_val = dow_idx_all[val_indices]

    print(f"  Train: {X_cont_train.shape[0]}  Val: {X_cont_val.shape[0]}")

    # ================================================================
    # Step 7: Standardize (fit on TRAIN only)
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 7: Standardizing (fit on TRAIN only)")
    print("=" * 60)

    # Fit on train set only — continuous feature scaler
    N_train = X_cont_train.shape[0]
    cont_train_flat = X_cont_train.reshape(-1, X_cont_train.shape[-1])  # [N_train*24, 71]
    cont_scaler = StandardScaler()
    cont_scaler.fit(cont_train_flat)

    X_cont_train_std = np.zeros_like(X_cont_train)
    for i in range(N_train):
        X_cont_train_std[i] = cont_scaler.transform(X_cont_train[i])

    N_val = X_cont_val.shape[0]
    X_cont_val_std = np.zeros_like(X_cont_val)
    for i in range(N_val):
        X_cont_val_std[i] = cont_scaler.transform(X_cont_val[i])

    # Standardize targets — fit on TRAIN targets only
    y_scaler = MaskedTargetScaler()
    y_scaler.fit(Y_train, Y_mask_train)
    Y_train_std = y_scaler.transform(Y_train, Y_mask_train)
    Y_val_std = y_scaler.transform(Y_val, Y_mask_val)

    print(f"  cont_scaler: mu∈[{cont_scaler.mu.min():.4f},{cont_scaler.mu.max():.4f}], "
          f"σ∈[{cont_scaler.sigma.min():.4f},{cont_scaler.sigma.max():.4f}]")
    print(f"  y_scaler:    mu∈[{y_scaler.mu.min():.4f},{y_scaler.mu.max():.4f}], "
          f"σ∈[{y_scaler.sigma.min():.4f},{y_scaler.sigma.max():.4f}]")

    print(f"  target valid counts/dim: min={y_scaler.valid_counts.min()} "
          f"max={y_scaler.valid_counts.max()} "
          f"mean={y_scaler.valid_counts.mean():.1f}")

    # ================================================================
    # Step 8: Create DataLoaders
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 8: Creating DataLoaders")
    print("=" * 60)

    batch_size = 64

    # Fixed-seed generator for deterministic shuffle
    g = torch.Generator()
    g.manual_seed(seed)

    train_dataset = TrafficDataset(
        X_cont_train_std, Y_train_std, Y_mask_train,
        cell_train, scene_train, weather_train, hour_train, dow_train
    )
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_batch, pin_memory=True,
        num_workers=0,  # Windows: avoid multiprocessing issues
        generator=g,
    )

    # Validation categorical indices dict (for dual-mode validation)
    val_cat_dict = {
        'cell_idx': cell_val,
        'scene_idx': scene_val,
        'weather_idx': weather_val,
        'hour_idx': hour_val,
        'dow_idx': dow_val,
    }

    print(f"  Train batches: {len(train_loader)} × {batch_size}")
    print(f"  Val samples:   {N_val}")

    # ================================================================
    # Step 9: Train
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 9: Training")
    print("=" * 60)

    # Hyperparameters
    if grid_mode:
        hidden_dims = [256, 512]
        n_blocks_list = [2, 3, 4]
        dropout_list = [0.1, 0.2]
        lr = 1e-3
        print(f"  Grid search: {len(hidden_dims)}×{len(n_blocks_list)}×{len(dropout_list)} = "
              f"{len(hidden_dims)*len(n_blocks_list)*len(dropout_list)} combos")
    else:
        hidden_dims = [256]
        n_blocks_list = [3]
        dropout_list = [0.2]
        lr = 1e-3

    best_unknown_mapeauc_overall = -1.0
    best_config = None
    best_model = None

    for hidden_dim in hidden_dims:
        for n_blocks in n_blocks_list:
            for dropout in dropout_list:
                config_str = f"H={hidden_dim} B={n_blocks} D={dropout}"
                print(f"\n  {'-'*50}")
                print(f"  Training: {config_str}")
                print(f"  {'-'*50}")

                model = TabularResNet(
                    n_cells=len(cell_vocab),
                    n_scenes=len(scene_vocab),
                    n_weather_types=len(weather_vocab),
                    hidden_dim=hidden_dim,
                    n_blocks=n_blocks,
                    dropout=dropout,
                ).to(DEVICE)

                n_params = model.count_parameters()
                print(f"  Parameters: {n_params['trainable']:,} trainable")

                best_unknown, best_normal, best_epoch = train_model(
                    model, train_loader, X_cont_val_std, val_cat_dict,
                    y_scaler, Y_val, Y_mask_val,
                    device=DEVICE,
                    epochs=500 if not quick_mode else 50,
                    lr=lr, early_stop_patience=30 if not quick_mode else 10,
                    verbose=True
                )

                unknown_score = 5000.0 * best_unknown
                normal_score = 5000.0 * best_normal
                print(f"  Result: best_unknown_mapeauc={best_unknown:.6f} "
                      f"(Score={unknown_score:.1f})  "
                      f"best_normal_at_this_epoch={best_normal:.6f} "
                      f"(Score={normal_score:.1f})  epoch={best_epoch}")

                if best_unknown > best_unknown_mapeauc_overall:
                    best_unknown_mapeauc_overall = best_unknown
                    best_config = (hidden_dim, n_blocks, dropout)
                    best_model = model
                    print(f"  [NEW BEST by forced-unknown MAPEAUC]")

    # ================================================================
    # Step 9: Export weights
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 9: Exporting weights")
    print("=" * 60)

    best_hidden, best_blocks, best_dropout = best_config
    print(f"  Best config: H={best_hidden}, blocks={best_blocks}, dropout={best_dropout}")
    print(f"  Best forced-unknown MAPEAUC: {best_unknown_mapeauc_overall:.6f}")
    print(f"  Best forced-unknown Score:   {5000.0 * best_unknown_mapeauc_overall:.1f}")

    export_weights(best_model, MODEL_DIR, cont_scaler, y_scaler)

    # Also save best model as PyTorch checkpoint
    torch.save(best_model.state_dict(), os.path.join(MODEL_DIR, 'model.pt'))
    # Save hyperparams
    with open(os.path.join(MODEL_DIR, 'best_config.json'), 'w') as f:
        json.dump({
            'seed': seed,
            'hidden_dim': best_hidden,
            'n_blocks': best_blocks,
            'dropout': best_dropout,
            'val_forced_unknown_mapeauc': float(best_unknown_mapeauc_overall),
        }, f, indent=2)

    # ================================================================
    # Step 10: Verify NumPy forward pass (strengthened — both modes)
    # ================================================================
    print("\n" + "=" * 60)
    print("  Step 10: Verifying NumPy forward pass (standardised + postprocessed)")
    print("=" * 60)

    from importlib import reload
    sys.path.insert(0, MODEL_DIR)
    import function
    function = reload(function)

    np_model = function.TabularResNetNumpy()
    np_model.load(MODEL_DIR)

    def _check_consistency(mode_label, cell_idx_for_np):
        """Compare PyTorch and NumPy outputs at standardised AND postprocessed levels."""
        best_model.eval()

        # Build PyTorch inputs
        torch_cont = torch.from_numpy(X_cont_val_std[:5]).float().to(DEVICE)
        torch_cat = {
            'cell_idx': torch.from_numpy(cell_idx_for_np[:5].astype(np.int64)).long().to(DEVICE),
            'scene_idx': torch.from_numpy(scene_val[:5].astype(np.int64)).long().to(DEVICE),
            'weather_idx': torch.from_numpy(weather_val[:5].astype(np.int64)).long().to(DEVICE),
            'hour_idx': torch.from_numpy(hour_val[:5].astype(np.int64)).long().to(DEVICE),
            'dow_idx': torch.from_numpy(dow_val[:5].astype(np.int64)).long().to(DEVICE),
        }

        with torch.no_grad():
            torch_std = best_model(torch_cont, torch_cat).cpu().numpy()

        # Build NumPy inputs
        np_cont = X_cont_val_std[:5].astype(np.float64)
        np_cat = {
            'cell_idx': cell_idx_for_np[:5].astype(np.int64),
            'scene_idx': scene_val[:5].astype(np.int64),
            'weather_idx': weather_val[:5].astype(np.int64),
            'hour_idx': hour_val[:5].astype(np.int64),
            'dow_idx': dow_val[:5].astype(np.int64),
        }
        np_std = np_model.forward(np_cont, np_cat)

        # ---- Standardised-level check ----
        abs_diff_std = np.abs(torch_std - np_std)
        max_abs_std = float(np.max(abs_diff_std))
        mean_abs_std = float(np.mean(abs_diff_std))

        # Relative difference (avoid div-by-zero)
        denom = np.maximum(np.abs(torch_std), 1e-10)
        rel_diff_std = abs_diff_std / denom
        max_rel_std = float(np.max(rel_diff_std))

        print(f"\n  [{mode_label}] Standardised output:")
        print(f"    max  |torch - numpy| = {max_abs_std:.6e}")
        print(f"    mean |torch - numpy| = {mean_abs_std:.6e}")
        print(f"    max  relative diff   = {max_rel_std:.6e}")

        if max_abs_std > 1e-4:
            # Report error distribution before failing
            flat_abs = abs_diff_std.flatten()
            p50 = float(np.percentile(flat_abs, 50))
            p90 = float(np.percentile(flat_abs, 90))
            p99 = float(np.percentile(flat_abs, 99))
            worst_idx = int(np.argmax(flat_abs))
            print(f"    [ERROR DETAIL] percentiles: P50={p50:.6e} P90={p90:.6e} P99={p99:.6e}")
            print(f"    [ERROR DETAIL] worst element index={worst_idx} "
                  f"torch={torch_std.flatten()[worst_idx]:.8f} "
                  f"numpy={np_std.flatten()[worst_idx]:.8f}")
            raise RuntimeError(
                f'[{mode_label}] PyTorch/NumPy standardised-output max absolute difference '
                f'{max_abs_std:.6e} exceeds threshold 1e-4. '
                f'The exported model is NOT usable for submission.'
            )

        # ---- Inverse-transform + postprocess check ----
        torch_raw = y_scaler.inverse_transform(torch_std)
        torch_post = np.maximum(torch_raw, 0.0)  # same as postprocess_predictions

        np_raw = y_scaler.inverse_transform(np_std)
        np_post = np.maximum(np_raw, 0.0)

        abs_diff_post = np.abs(torch_post - np_post)
        max_abs_post = float(np.max(abs_diff_post))

        print(f"  [{mode_label}] Postprocessed output:")
        print(f"    max  |torch - numpy| = {max_abs_post:.6e}")

        if max_abs_post > 1e-4:
            raise RuntimeError(
                f'[{mode_label}] PyTorch/NumPy postprocessed-output max absolute difference '
                f'{max_abs_post:.6e} exceeds threshold 1e-4.'
            )

        print(f"  [{mode_label}] OK — within 1e-4 threshold")

        return {
            'max_abs_std': max_abs_std,
            'mean_abs_std': mean_abs_std,
            'max_rel_std': max_rel_std,
            'max_abs_post': max_abs_post,
        }

    # Normal-cell check
    normal_consistency = _check_consistency('normal-cell', cell_val.astype(np.int64))

    # Forced-unknown-cell check (all cell_idx = 0)
    forced_cell_idx = np.zeros_like(cell_val, dtype=np.int64)
    forced_consistency = _check_consistency('forced-unknown-cell', forced_cell_idx)

    print(f"\n  [summary] PyTorch/NumPy consistency verified for both modes")
    print(f"  [summary] Standardised:  max_abs = {max(normal_consistency['max_abs_std'], forced_consistency['max_abs_std']):.6e}")
    print(f"  [summary] Postprocessed: max_abs = {max(normal_consistency['max_abs_post'], forced_consistency['max_abs_post']):.6e}")

    # ================================================================
    # Done
    # ================================================================
    total_time = time.time() - t_total
    print(f"\n{'='*60}")
    print(f"  Training complete")
    print(f"{'='*60}")
    print(f"  Seed:         {seed}")
    print(f"  Total time:   {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"  Device:       {DEVICE}")
    print(f"  Best config:  H={best_hidden}, blocks={best_blocks}, dropout={best_dropout}")
    print(f"  Val forced-unknown MAPEAUC:  {best_unknown_mapeauc_overall:.6f}")
    print(f"  Val forced-unknown Score:    {5000.0 * best_unknown_mapeauc_overall:.1f}")

    # List saved files
    print(f"\n  Model files ({MODEL_DIR}/):")
    for fn in sorted(os.listdir(MODEL_DIR)):
        fpath = os.path.join(MODEL_DIR, fn)
        size_bytes = os.path.getsize(fpath)
        if size_bytes >= 1024**2:
            size_str = f'{size_bytes / 1024**2:.2f} MiB'
        elif size_bytes >= 1024:
            size_str = f'{size_bytes / 1024:.1f} KiB'
        else:
            size_str = f'{size_bytes} B'
        print(f"    {fn:<35s} {size_str:>12s}")

    return best_unknown_mapeauc_overall


if __name__ == '__main__':
    main()

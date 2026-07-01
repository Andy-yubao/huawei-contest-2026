# P1 Current Status

> Last updated: 2026-07-02

## Current stage

**Stage 4 completed.** Clean v2 baseline trained with fixed seed 2026 on the repaired pipeline.
**Next stage:** Review clean-v2 result and decide the first controlled ablation.

## Trusted invariants

| Invariant | Value |
|---|---|
| Valid continuous windows | 11,685 |
| Automated tests | 40 passing (9 Stage-1 + 13 Stage-2 + 18 Stage-3) |
| Raw labels preserve NIL | OK |
| Training/inference share history imputation | OK |
| Train/val split | Prediction date < 2024-08-15 (train), >= 2024-08-15 (val) |
| Train samples | 8,765 |
| Val samples | 2,920 |
| Primary selection metric | forced-unknown-cell MAPEAUC |
| Best trusted baseline | Recent-7-day hourly median |
| MAPEAUC | 0.743290 |
| Score | 3,716.45 |
| R0.2 | 0.515463 |
| R0.3 | 0.724870 |
| R0.4 | 0.836531 |
| R0.5 | 0.896296 |

### Stage 4 -- Clean v2 baseline

- Repaired 3 pre-training consistency issues: shared prediction post-processing, fixed random seed (2026), strengthened PyTorch/NumPy verification (1e-4 threshold, dual-mode).
- Trained TabularResNet H=256 B=3 D=0.2 with clean date-isolated split.
- Best forced-unknown MAPEAUC: **0.672407** (Score: 3362.04) at epoch 9.
- Best normal MAPEAUC at same epoch: 0.668760 (Score: 3343.80).
- **Below 7-day median baseline by 0.070883** (baseline: 0.743290).
- PyTorch/NumPy consistency: standardised max_abs=4.00e-07, postprocessed max_abs=9.37e-06 (both < 1e-4).
- Training code commit: b974182.
- 51 automated tests passing (40 Stage 1-3 + 11 Stage 4).
- Log: docs/runs/p1_v2_clean_seed2026.log

## Completed work

### Stage 1 -- Data pipeline integrity

- Training time fields changed from string sort to real `datetime` parsing and sorting.
- Every training window explicitly checked for exactly 360 consecutive hours.
- Candidate windows identified: 11,686.
- Legitimate windows: 11,685 (1 skipped -- cell 2062 missing a complete day).
- 9 automated tests, all passing.

### Stage 2 -- Shared NIL imputation

- Training and inference share one pure-NumPy history NIL-filling function (`history_imputation.py`).
- Only the 336-hour history preceding the current sample is filled.
- The 24-hour label horizon retains original `np.nan` values.
- Label mask uses `np.isfinite(target_raw)`.
- Target scaler uses only valid (finite) labels.
- Loss is masked SmoothL1 (missing labels do not contribute to loss, gradient, normalization, or validation).
- 22 total tests passing (Stage 1 + Stage 2).
- Legitimate continuous windows unchanged at 11,685.

### Stage 3 -- Validation protocol repair

- Replaced sample-level 80/20 split with deterministic prediction-date boundary (2024-08-15).
- All fit objects (cont_scaler, MaskedTargetScaler, cell/scene vocabs) built from training data only.
- Weather vocab built from all dates (global lookup table, non-cell-specific). Hour/dow mappings are fixed (0-23, 0-6), not learned.
- Cell vocab: index 0 = UNKNOWN, training cells from index 1. Validation cells unseen in training map to 0.
- Dual-mode validation: `normal-cell` (actual cell indices) and `forced-unknown-cell` (all cell_idx=0).
- Early stopping and best checkpoint driven by forced-unknown MAPEAUC (normal-cell is diagnostic only).
- New modules: `validation_protocol.py` (split + dual-mode validation), `test_validation_protocol.py` (18 tests).
- 40 total tests passing.

### Stage 4 -- Pre-training repairs + clean v2 baseline

- Created shared `prediction_postprocess.py` — validation and inference use the same `postprocess_predictions()`.
- Fixed random seed: seed=2026, configures random/numpy/torch/cuda, CUDA deterministic mode, explicit DataLoader generator.
- Strengthened PyTorch/NumPy consistency: checks both normal and forced-unknown modes, threshold 1e-4, throws on failure, compares both standardised and postprocessed outputs.
- Trained clean v2: TabularResNet H=256 B=3 D=0.2, forced-unknown MAPEAUC=0.672407 at epoch 9.
- Below 7-day median baseline (0.743290) by 0.070883.
- Pytorch/NumPy consistency: standardised max_abs=4.00e-07, postprocessed max_abs=9.37e-06.
- 51 total tests passing (11 new Stage 4 tests).

## Best trusted baseline

Full prediction-date split:
- **Train:** prediction date < 2024-08-15
- **Validation:** prediction date >= 2024-08-15
- **Validation samples:** 2,920

| Model | MAPEAUC | Score | R0.2 | R0.3 | R0.4 | R0.5 |
|---|---|---|---|---|---|---|
| Recent-7-day same-hour median | 0.743290 | 3716.45 | 0.515463 | 0.724870 | 0.836531 | 0.896296 |
| 14-day same-hour median | 0.741000 | 3705.00 | -- | -- | -- | -- |

## Unresolved issues

1. **v2 baseline below 7-day median** -- forced-unknown MAPEAUC 0.672407 vs baseline 0.743290 (gap 0.070883). Model does not outperform simple heuristic on this split.
2. **Cell Embedding leakage (partially addressed)** -- validation cells are known; forced-unknown mode now provides worst-case estimate. Forced-unknown MAPEAUC (0.672407) slightly higher than normal (0.668760) — unexpected; suggests cell embedding may be unhelpful for current training cells.
3. **lag1/2/3 semantics** -- semantically inaccurate for direct 24-step prediction.
4. **All-NIL test history** -- currently filled with zeros. Better fallback needed.
5. **Weather year anomaly** -- some weather rows appear to have year 2014 instead of 2024.

## Next approved task

**Review clean-v2 result and decide the first controlled ablation.**
Do NOT unilaterally architect a new model. The user will decide the next experiment based on the Stage 4 result.

## Trusted / untrusted results

### OK Trusted

| Entry | MAPEAUC | Score | Why |
|---|---|---|---|
| Recent-7-day same-hour median | 0.743290 | 3716.45 | Clean date split; no model leakage |
| 14-day same-hour median | 0.741000 | 3705.00 | Clean date split; no model leakage |
| p1-v2-clean-seed2026 (forced-unknown) | 0.672407 | 3362.04 | Stage 4; seed=2026; clean date split; dual-mode; below baseline |
| p1-v2-clean-seed2026 (normal) | 0.668760 | 3343.80 | Stage 4; seed=2026; clean date split; dual-mode |

### Warning Historical -- not trusted as model benchmarks

| Entry | MAPEAUC | Score | Why untrusted |
|---|---|---|---|
| Old online P1 score | -- | 2975.89 | Pre-dates all cleanup; unknown validation |
| v1 internal validation | ~0.5914 | -- | Time axis broken by string sort; labels filled before split |
| v2 internal validation | ~0.6583 | -- | Same time-axis + split bugs; Cell Embedding trained on known cells only |

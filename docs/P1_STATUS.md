# P1 Current Status

> Last updated: 2026-07-01

## Current stage

**Stage 3 completed.** Validation protocol repaired: date-isolated split + dual-mode (normal/forced-unknown) evaluation.
**Next stage:** Retrain v2 from scratch on the clean pipeline (no architecture or feature changes).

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

1. **Cell Embedding leakage (partially addressed)** -- validation cells are known; forced-unknown mode now provides worst-case estimate.
2. **lag1/2/3 semantics** -- semantically inaccurate for direct 24-step prediction.
3. **All-NIL test history** -- currently filled with zeros. Better fallback needed.
4. **Weather year anomaly** -- some weather rows appear to have year 2014 instead of 2024.
5. **v2 model not yet retrained** on the clean pipeline. Existing v2 results predate Stages 1-3.

## Next approved task

**Retrain v2 from scratch on the clean pipeline:**
- Use date-isolated split and dual-mode validation from Stage 3.
- No architecture or feature changes -- same model structure, embeddings, hidden_dim, blocks, dropout.
- Report both normal-cell and forced-unknown-cell MAPEAUC.
- Primary success criterion: forced-unknown MAPEAUC must exceed baseline (0.743290).

## Trusted / untrusted results

### OK Trusted

| Entry | MAPEAUC | Score | Why |
|---|---|---|---|
| Recent-7-day same-hour median | 0.743290 | 3716.45 | Clean date split; no model leakage |
| 14-day same-hour median | 0.741000 | 3705.00 | Clean date split; no model leakage |

### Warning Historical -- not trusted as model benchmarks

| Entry | MAPEAUC | Score | Why untrusted |
|---|---|---|---|
| Old online P1 score | -- | 2975.89 | Pre-dates all cleanup; unknown validation |
| v1 internal validation | ~0.5914 | -- | Time axis broken by string sort; labels filled before split |
| v2 internal validation | ~0.6583 | -- | Same time-axis + split bugs; Cell Embedding trained on known cells only |

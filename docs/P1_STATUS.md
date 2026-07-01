# P1 Current Status

> Last updated: 2026-07-01
> Branch: `docs/p1-state-handoff`

## Current stage

**Stage 2 completed.** Data pipeline and shared imputation are clean.
**Next stage:** Validation protocol repair.

## Trusted invariants

| Invariant | Value |
|---|---|
| Valid continuous windows | 11,685 |
| Automated tests | 22 passing |
| Raw labels preserve NIL | ✅ |
| Training/inference share history imputation | ✅ |
| Best trusted baseline | Recent-7-day hourly median |
| MAPEAUC | 0.743290 |
| Score | 3,716.45 |
| R0.2 | 0.515463 |
| R0.3 | 0.724870 |
| R0.4 | 0.836531 |
| R0.5 | 0.896296 |

## Completed work

### Stage 1 — Data pipeline integrity

- Training time fields changed from string sort to real `datetime` parsing and sorting.
- Every training window explicitly checked for exactly 360 consecutive hours.
- Candidate windows identified: 11,686.
- Legitimate windows: 11,685 (1 skipped — cell 2062 missing a complete day).
- 9 automated tests, all passing.

### Stage 2 — Shared NIL imputation

- Training and inference share one pure-NumPy history NIL-filling function (`history_imputation.py`).
- Only the 336-hour history preceding the current sample is filled.
- The 24-hour label horizon retains original `np.nan` values.
- Label mask uses `np.isfinite(target_raw)`.
- Target scaler uses only valid (finite) labels.
- Loss is masked SmoothL1 (missing labels do not contribute to loss, gradient, normalization, or validation).
- 22 total tests passing (Stage 1 + Stage 2).
- Legitimate continuous windows unchanged at 11,685.

## Best trusted baseline

Full prediction-date split:
- **Train:** prediction date < 2024-08-15
- **Validation:** prediction date ≥ 2024-08-15
- **Validation samples:** 2,920

| Model | MAPEAUC | Score | R0.2 | R0.3 | R0.4 | R0.5 |
|---|---|---|---|---|---|---|
| Recent-7-day same-hour median | 0.743290 | 3716.45 | 0.515463 | 0.724870 | 0.836531 | 0.896296 |
| 14-day same-hour median | 0.741000 | 3705.00 | — | — | — | — |

## Unresolved issues

1. **Validation protocol is broken** — main training still uses sample-level 80/20 split; same prediction date can appear in both train and validation.
2. **Cell Embedding leakage** — validation cells are known; test cells are all UNKNOWN. Separate reporting needed.
3. **lag1/2/3 semantics** — semantically inaccurate for direct 24-step prediction.
4. **All-NIL test history** — currently filled with zeros. Better fallback needed.
5. **Weather year anomaly** — some weather rows appear to have year 2014 instead of 2024.
6. **v2 model not yet retrained** on the clean pipeline. Existing v2 results predate Stages 1–2.

## Next approved task

**Validation protocol repair only:**
- Use full prediction-date boundary (e.g., date < threshold → train, date ≥ threshold → validation).
- Report metrics for both normal Cells and forced-UNKNOWN Cells.
- Do **not** modify model architecture, features, lag structure, or loss function.
- Do **not** start formal training of a new model.

## Trusted / untrusted results

### ✅ Trusted

| Entry | MAPEAUC | Score | Why |
|---|---|---|---|
| Recent-7-day same-hour median | 0.743290 | 3716.45 | Clean date split; no model leakage |
| 14-day same-hour median | 0.741000 | 3705.00 | Clean date split; no model leakage |

### ⚠️ Historical — not trusted as model benchmarks

| Entry | MAPEAUC | Score | Why untrusted |
|---|---|---|---|
| Old online P1 score | — | 2975.89 | Pre-dates all cleanup; unknown validation |
| v1 internal validation | ~0.5914 | — | Time axis broken by string sort; labels filled before split |
| v2 internal validation | ~0.6583 | — | Same time-axis + split bugs; Cell Embedding trained on known cells only |

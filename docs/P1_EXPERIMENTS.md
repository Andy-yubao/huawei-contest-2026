# P1 Experiment Log

> **Recording requirement:** Every formal training run must log:
> - Git commit hash
> - Random seed
> - Data split (exact date boundary or fold description)
> - Model architecture (layers, hidden dims, activation, norm)
> - Feature version (lag set, embeddings, engineered features)
> - Training hyperparameters (optimizer, LR, batch size, epochs, scheduler)
> - R0.2 / R0.3 / R0.4 / R0.5
> - MAPEAUC
> - Score
> - Whether the result is reproducible (same seed → same numbers)

---

## Experiment Table

| Run ID | Commit | Date | Validation scheme | Model | Change | MAPEAUC | Score | R0.2 | R0.3 | R0.4 | R0.5 | Trusted | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p1-v2-clean-seed2026 | b974182 (training code), recorded in branch p1/stage4-clean-v2-baseline | 2026-07-02 | Prediction date ≥ 2024-08-15 (date-isolated, dual-mode) | TabularResNet H=256 B=3 D=0.2 | Clean v2 baseline (Stage 4) | 0.672407 (forced-unknown), 0.668760 (normal) | 3362.04 | 0.417558 | 0.643285 | 0.778393 | 0.850393 | ✅ Yes | seed=2026; early stop epoch 9/39; below 0.743290 baseline by 0.070883; log: docs/runs/p1_v2_clean_seed2026.log |
| baseline-7d-median | N/A (reproduced after Stage 1–2, before Git tracking) | 2026-07-01 | Prediction date ≥ 2024-08-15 | Recent-7-day same-hour median | N/A (baseline) | 0.743290 | 3716.45 | 0.515463 | 0.724870 | 0.836531 | 0.896296 | ✅ Yes | 2920 val samples; clean date split |
| baseline-14d-median | N/A (reproduced after Stage 1–2, before Git tracking) | 2026-07-01 | Prediction date ≥ 2024-08-15 | 14-day same-hour median | N/A (baseline) | 0.741000 | 3705.00 | — | — | — | — | ✅ Yes | Clean date split |
| v2-internal | pre-clean-pipeline | ~2026-06-30 | Sample-level 80/20 | Deep MLP + Embedding + ResNet blocks | v1→v2 architecture | ~0.6583 | — | — | — | — | — | ❌ No | Time axis string-sorted; labels filled before split; Cell Embedding on known cells only |
| v1-internal | pre-clean-pipeline | ~2026-06-29 | Sample-level 80/20 | Single-hidden MLP (H=128) + Ridge | Initial baseline | ~0.5914 | — | — | — | — | — | ❌ No | Same time-axis + split bugs as v2 |
| online-p1-score | pre-clean-pipeline | ~2026-06-28 | Unknown (online platform) | Unknown | — | — | 2975.89 | — | — | — | — | ❌ No | Pre-dates all cleanup; unknown validation method |

## Notes

- **pre-clean-pipeline** means the run predates the Stage 1–2 data pipeline cleanup (datetime sorting, 360h continuity check, shared NIL imputation). This label is used only for old v1, v2, and online results — not for the trusted baselines. Do not use pre-clean-pipeline entries as current model benchmarks.
- Only the two baseline rows (7d-median, 14d-median) are currently trusted. All model training results must be reproduced on the clean pipeline before being marked trusted.
- Score is computed as `Score = 5000 × MAPEAUC`.

# P1 Design Decisions

> These decisions are binding. Do not reverse without explicit approval and a new entry here.

---

## Decision 1: Training can use PyTorch + GPU

- **Decision:** Training phase has no library restrictions. Only the submitted inference code is NumPy-only.
- **Reason:** Contest rules explicitly state "training is offline and unrestricted"; only online inference is constrained to Python 3.10.12 + NumPy.
- **Consequence:** We can use PyTorch, CUDA, and any third-party library during training. Exported weights must be loadable by pure NumPy at inference time.

## Decision 2: Raw CSV data files are immutable

- **Decision:** Files under `线上阶段数据集/` must never be modified by any script or agent.
- **Reason:** These are competition-provided datasets. Modification would corrupt reproducibility.
- **Consequence:** All preprocessing, cleaning, and imputation must happen in memory or in derived files.

## Decision 3: Time must use real datetime sorting

- **Decision:** Training samples must be ordered by actual `datetime` values, not string representations.
- **Reason:** String sorting of time fields produces incorrect temporal order (e.g., "2024-08-01 10:00" before "2024-08-01 09:00" in some formats). This breaks train/validation splits and window construction.
- **Consequence:** All time handling must parse to `datetime` objects before sorting or comparison.

## Decision 4: Training windows must be exactly 360 consecutive hours

- **Decision:** Every training window is explicitly checked for temporal continuity (no gaps, exactly 360 hours).
- **Reason:** Gaps in the time series produce invalid feature histories. Using incomplete windows silently degrades model quality.
- **Consequence:** Any window with missing hours is skipped. Of 11,686 candidate windows, 11,685 passed; 1 was rejected (cell 2062 missing a complete day).

## Decision 5: History imputation uses only the 336 hours before the sample

- **Decision:** NIL values in the 336-hour history are filled using only information from within that same 336-hour window (forward fill, backward fill for leading gaps, same-clock-hour mean, zero fallback).
- **Reason:** Prevents future information from leaking into the history. Keeps training and inference behavior identical.
- **Consequence:** The `fill_history_nil()` function in `history_imputation.py` is the single shared implementation used by both training and inference.

## Decision 6: Label NIL values are preserved and masked

- **Decision:** The 24-hour label horizon retains original `np.nan` values. A boolean mask (`np.isfinite(target_raw)`) excludes them from loss, gradient, normalization, and validation metrics.
- **Reason:** Filling label NILs would train the model to predict synthetic values, distorting evaluation.
- **Consequence:** Loss function uses masked SmoothL1. Target scaler statistics are computed only from finite labels.

## Decision 7: Training and inference must share preprocessing code

- **Decision:** The history imputation function and any normalization/scaling logic must be the exact same code path for training and submission inference.
- **Reason:** Any discrepancy between training-time and inference-time preprocessing causes silent accuracy degradation that cannot be detected offline.
- **Consequence:** `history_imputation.py` lives in `p1_predict/model/` (the submission directory) and is imported by training scripts.

## Decision 8: Current trusted baseline is recent-7-day same-hour median

- **Decision:** MAPEAUC 0.743290 (Score 3716.45) is the baseline all future models must beat.
- **Reason:** This baseline uses a clean prediction-date split (train < 2024-08-15, validation ≥ 2024-08-15) with no model leakage.
- **Consequence:** No model should be considered an improvement unless it exceeds 0.743290 MAPEAUC on the same clean split, with both normal-Cell and UNKNOWN-Cell reporting.

## Decision 9: No model comparisons until validation protocol is repaired

- **Decision:** Do not compare new models against each other or against baselines until the validation protocol is fixed.
- **Reason:** The current sample-level 80/20 split allows the same prediction date to appear in both train and validation, inflating apparent performance.
- **Consequence:** The next approved task is validation protocol repair. Only after that can models be fairly compared.

## Decision 10: Cell ID is not inherently generalizable

- **Decision:** The raw Cell ID feature cannot be assumed to generalize from training to test data.
- **Reason:** Training and test sets have disjoint Cell IDs. Any model that memorizes Cell-specific patterns will fail on test.
- **Consequence:** Cell Embedding layers must handle UNKNOWN cells gracefully. Validation must separately report performance on known vs. UNKNOWN cells.

## Decision 11: One variable change per experiment

- **Decision:** Each experiment must change exactly one major variable (architecture, feature set, hyperparameter, loss function, etc.).
- **Reason:** Changing multiple variables simultaneously makes it impossible to attribute performance changes.
- **Consequence:** Experiment logs must clearly state what single variable was changed relative to the previous run.

## Decision 12: Agent implements, does not redesign

- **Decision:** Coding agents (Claude Code, ChatGPT Codex, etc.) implement and debug according to user-provided specifications. They do not unilaterally replace architectures, losses, splits, or metrics.
- **Reason:** The user owns model design decisions. Agents are execution tools, not autonomous researchers.
- **Consequence:** If an agent believes a design choice is suboptimal, it reports the concern but does not act on it without approval. If a specification conflicts with the code, the agent stops and reports.

## Decision 13: Validation must use full prediction-date isolation

- **Decision:** Train/validation split must use a deterministic prediction-date boundary (currently 2024-08-15), not sample-level random or percentage-based splits.
- **Reason:** Sample-level splits allow the same prediction date to appear in both train and validation, inflating apparent performance through temporal leakage. A date boundary mimics the real train/test separation.
- **Consequence:** The split boundary is `prediction_date < 2024-08-15` for train, `>= 2024-08-15` for validation. This yields 8,765 train and 2,920 validation samples from the current 11,685 clean windows. No date appears in both sets.

## Decision 14: Model selection and early stopping use forced-unknown MAPEAUC

- **Decision:** The primary metric for checkpoint selection and early stopping is forced-unknown-cell MAPEAUC (all validation cell indices set to 0). Normal-cell MAPEAUC is recorded for diagnostics only and does not influence model selection.
- **Reason:** Test data has completely disjoint Cell IDs from training data. A model that relies on Cell Embeddings for known cells will score deceptively well on normal-cell validation but fail on test. Forced-unknown mode provides a worst-case estimate of generalization.
- **Consequence:** `train_model()` tracks `best_unknown_mapeauc`, records `best_normal_mapeauc_at_best_unknown_epoch` for diagnostics, and restores weights based solely on forced-unknown performance.

## Decision 15: All fit objects use training data only

- **Decision:** Continuous feature scaler (StandardScaler), target scaler (MaskedTargetScaler), Cell vocab, and Scene vocab are built exclusively from training samples. Validation data is only transformed, never used for fitting.
- **Reason:** Using validation data during fitting leaks information about the validation distribution into the model, making validation metrics over-optimistic.
- **Consequence:** The pipeline order is: build windows -> split by date -> extract train cells -> build vocabs from train cells only -> fit scalers on train only. Fixed mappings (hour 0-23, dow 0-6) and weather vocab (global date-keyed lookup) are exempt from this requirement.

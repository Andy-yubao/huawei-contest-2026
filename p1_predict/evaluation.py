"""MAPEAUC计算：本地评估管线"""
import numpy as np


def compute_mapeauc(Y_true, Y_pred):
    """
    Compute MAPEAUC score per contest formula.

    Y_true: [N, 4] float64 — true KPI values
    Y_pred: [N, 4] float64 — predicted KPI values
    N = total prediction hours across all test samples

    Steps:
    1. Filter NIL values in Y_true
    2. Filter extreme low values (below 5th percentile per KPI)
    3. Compute MAPE for each remaining sample-hour
    4. R_t = proportion of MAPE < threshold t
    5. MAPEAUC = 0.25 * (R_0.2 + R_0.3 + R_0.4 + R_0.5)
    6. Score = max(100, 5000 * MAPEAUC)

    Returns: (mapeauc, details_dict)
    """
    if Y_true.ndim == 3:
        Y_true = Y_true.reshape(-1, Y_true.shape[-1])
        Y_pred = Y_pred.reshape(-1, Y_pred.shape[-1])

    N, n_kpi = Y_true.shape  # n_kpi = 4

    # Step 1: Filter NIL
    valid_mask = ~np.isnan(Y_true).any(axis=1)
    Y_true_valid = Y_true[valid_mask]
    Y_pred_valid = Y_pred[valid_mask]

    if len(Y_true_valid) == 0:
        return 0.0, {'error': 'no valid samples after NIL filter'}

    # Step 2: Filter extreme low values (5th percentile per KPI)
    low_mask = np.zeros(Y_true_valid.shape[0], dtype=bool)
    for j in range(n_kpi):
        p5 = np.percentile(Y_true_valid[:, j], 5)
        low_mask |= (Y_true_valid[:, j] < p5)

    keep_mask = ~low_mask
    Y_true_final = Y_true_valid[keep_mask]
    Y_pred_final = Y_pred_valid[keep_mask]

    if len(Y_true_final) == 0:
        return 0.0, {'error': 'no valid samples after low-value filter'}

    # Step 3: Compute MAPE per sample-hour
    # MAPE_i = (1/4) * sum_k |pred - true| / true
    abs_pct_error = np.abs(Y_pred_final - Y_true_final) / Y_true_final  # [M, 4]
    mape = np.mean(abs_pct_error, axis=1)  # [M] — one MAPE per sample-hour

    # Step 4: Compute ratios at thresholds
    thresholds = [0.2, 0.3, 0.4, 0.5]
    ratios = {}
    for t in thresholds:
        ratios[t] = np.mean(mape < t)

    # Step 5: MAPEAUC
    mapeauc = 0.25 * sum(ratios.values())

    # Step 6: Score
    score = max(100.0, 5000.0 * mapeauc)

    details = {
        'mapeauc': mapeauc,
        'score': score,
        'ratios': ratios,
        'n_before_filter': N,
        'n_after_nil_filter': len(Y_true_valid),
        'n_final': len(Y_true_final),
        'mape_mean': float(np.mean(mape)),
        'mape_median': float(np.median(mape)),
    }
    return mapeauc, details

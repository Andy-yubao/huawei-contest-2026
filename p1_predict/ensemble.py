"""加权集成：α搜索、融合预测"""
import numpy as np


def search_alpha(ridge_pred, mlp_pred, Y_true):
    """
    Search optimal ensemble weight α on validation set.
    Final = α * Ridge + (1-α) * MLP

    ridge_pred: [N, K] float64
    mlp_pred: [N, K] float64
    Y_true: [N, K] float64

    Returns: best_alpha (float)
    """
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    best_alpha = 0.5
    best_mae = float('inf')

    for alpha in alphas:
        ensemble_pred = alpha * ridge_pred + (1.0 - alpha) * mlp_pred
        mae = np.mean(np.abs(ensemble_pred - Y_true))
        if mae < best_mae:
            best_mae = mae
            best_alpha = alpha

    print(f"  Ensemble: best α={best_alpha}, val MAE={best_mae:.6f}")
    return best_alpha


def ensemble_predict(ridge_pred, mlp_pred, alpha):
    """Weighted ensemble prediction."""
    return alpha * ridge_pred + (1.0 - alpha) * mlp_pred

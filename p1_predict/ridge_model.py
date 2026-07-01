"""Ridge回归：闭式解训练、λ CV搜索、权重导出"""
import numpy as np


def train_ridge(X_train, Y_train, X_val, Y_val, lambdas=None):
    """
    Multi-output Ridge regression with λ search via validation MAE.

    X_train: [N, D] float64 — training features
    Y_train: [N, K] float64 — training targets (K=96 for 24h×4KPI)
    X_val: [N_val, D] float64
    Y_val: [N_val, K] float64
    lambdas: list of λ candidates (default: [0.01, 0.1, 1.0, 10.0, 100.0])

    Returns: W [D, K], best_lambda (float)

    Uses np.linalg.solve (NOT np.linalg.inv) for numerical stability.
    """
    if lambdas is None:
        lambdas = [0.01, 0.1, 1.0, 10.0, 100.0]

    N, D = X_train.shape
    K = Y_train.shape[1]

    XtX = X_train.T @ X_train  # [D, D]
    XtY = X_train.T @ Y_train  # [D, K]

    best_lambda = lambdas[0]
    best_score = float('inf')
    best_W = None

    for lam in lambdas:
        # Solve: (XtX + λI) W = XtY  using Cholesky-like solve
        A = XtX + lam * np.eye(D, dtype=np.float64)
        W = np.linalg.solve(A, XtY)  # [D, K]

        # Validation MAE
        Y_pred = X_val @ W  # [N_val, K]
        mae = np.mean(np.abs(Y_pred - Y_val))

        if mae < best_score:
            best_score = mae
            best_lambda = lam
            best_W = W

    print(f"  Ridge: best λ={best_lambda}, val MAE={best_score:.6f}")
    return best_W, best_lambda


def ridge_predict(X, W):
    """
    Ridge inference: X @ W → predictions.
    X: [N, D], W: [D, K]
    Returns: [N, K]
    """
    return X @ W


def save_ridge_weights(W, path):
    """Save Ridge weight matrix to .npy file."""
    np.save(path, W)


def load_ridge_weights(path):
    """Load Ridge weight matrix from .npy file."""
    return np.load(path)

"""浅层MLP：SGD+Momentum训练、MAE loss、早停、权重导出"""

import numpy as np
import os


class MLP:
    """两层全连接网络：Linear(D→H) → ReLU → Linear(H→K)."""

    def __init__(self, D, H, K, lr=0.01, momentum=0.9, l2_reg=1e-4, seed=42):
        rng = np.random.RandomState(seed)

        # He initialization: W ~ N(0, sqrt(2 / fan_in))
        self.W1 = rng.randn(D, H).astype(np.float64) * np.sqrt(2.0 / D)
        self.b1 = np.zeros((1, H), dtype=np.float64)
        self.W2 = rng.randn(H, K).astype(np.float64) * np.sqrt(2.0 / H)
        self.b2 = np.zeros((1, K), dtype=np.float64)

        # Momentum velocity caches
        self.v_W1 = np.zeros_like(self.W1)
        self.v_b1 = np.zeros_like(self.b1)
        self.v_W2 = np.zeros_like(self.W2)
        self.v_b2 = np.zeros_like(self.b2)

        # Hyperparams
        self.lr = lr
        self.momentum = momentum
        self.l2_reg = l2_reg
        self.lr_decay = 0.99

        # Best weight storage for early stopping
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
        self._best_epoch = 0

        # Intermediate activations populated by forward()
        self.Z1 = None
        self.A1 = None
        self.Y_pred = None

    def forward(self, X):
        """Forward pass.  X: [B, D], returns [B, K]."""
        self.Z1 = X @ self.W1 + self.b1            # [B, H]
        self.A1 = np.maximum(0, self.Z1)            # ReLU
        self.Y_pred = self.A1 @ self.W2 + self.b2   # [B, K]
        return self.Y_pred

    def compute_loss(self, X, Y):
        """MAE + L2 weight decay."""
        Y_pred = self.forward(X)
        mae = np.mean(np.abs(Y_pred - Y))
        l2_term = 0.5 * self.l2_reg * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
        return mae + l2_term

    def backward(self, X, Y):
        """Backprop + SGD-Momentum update for one mini-batch."""
        B = X.shape[0]

        # Gradient of MAE loss w.r.t. Y_pred: sign(Y_pred - Y) / B
        dY = np.sign(self.Y_pred - Y) / B          # [B, K]

        # W2 gradients (include L2 reg)
        dW2 = self.A1.T @ dY + self.l2_reg * self.W2   # [H, K]
        db2 = np.sum(dY, axis=0, keepdims=True)         # [1, K]

        # Backprop through ReLU
        dA1 = dY @ self.W2.T                             # [B, H]
        dZ1 = dA1 * (self.Z1 > 0).astype(np.float64)     # ReLU derivative

        # W1 gradients (include L2 reg)
        dW1 = X.T @ dZ1 + self.l2_reg * self.W1          # [D, H]
        db1 = np.sum(dZ1, axis=0, keepdims=True)         # [1, H]

        # SGD + Momentum update
        self.v_W2 = self.momentum * self.v_W2 - self.lr * dW2
        self.W2 += self.v_W2
        self.b2 -= self.lr * db2

        self.v_W1 = self.momentum * self.v_W1 - self.lr * dW1
        self.W1 += self.v_W1
        self.b1 -= self.lr * db1

    def train(self, X_train, Y_train, X_val, Y_val,
              epochs=500, batch_size=64, early_stop_patience=10, verbose=True):
        """Full training loop with mini-batch SGD, early stopping, and LR decay."""
        N = X_train.shape[0]
        self.best_val_loss = float('inf')
        self.epochs_without_improvement = 0
        self._best_epoch = 0

        for epoch in range(epochs):
            # Shuffle training data
            idx = np.random.permutation(N)
            X_shuf = X_train[idx]
            Y_shuf = Y_train[idx]

            # Mini-batch SGD
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                Xb = X_shuf[start:end]
                Yb = Y_shuf[start:end]
                self.forward(Xb)
                self.backward(Xb, Yb)

            # Validation after each epoch
            val_pred = self.forward(X_val)
            val_mae = np.mean(np.abs(val_pred - Y_val))
            val_l2 = 0.5 * self.l2_reg * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
            val_loss = val_mae + val_l2

            # Early stopping / best weight tracking
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.epochs_without_improvement = 0
                self._best_epoch = epoch
                self._save_best()
            else:
                self.epochs_without_improvement += 1

            # Learning rate decay
            self.lr *= self.lr_decay

            # Progress reporting
            if verbose and epoch % 50 == 0:
                print(f"  Epoch {epoch:4d}/{epochs}  val_loss={val_loss:.6f}  "
                      f"best={self.best_val_loss:.6f}  lr={self.lr:.6f}  "
                      f"patience={self.epochs_without_improvement}/{early_stop_patience}")

            # Early stop
            if self.epochs_without_improvement >= early_stop_patience:
                if verbose:
                    print(f"  早停 @ epoch {epoch}，恢复最佳权重 (epoch {self._best_epoch})")
                break

        # Restore best weights at end of training
        self.restore_best()

    def _save_best(self):
        """Snapshot current weights as best."""
        self.best_W1 = self.W1.copy()
        self.best_b1 = self.b1.copy()
        self.best_W2 = self.W2.copy()
        self.best_b2 = self.b2.copy()

    def restore_best(self):
        """Restore weights from best snapshot."""
        self.W1 = self.best_W1.copy()
        self.b1 = self.best_b1.copy()
        self.W2 = self.best_W2.copy()
        self.b2 = self.best_b2.copy()

    def save_weights(self, dir_path):
        """Save W1, b1, W2, b2 as .npy files in dir_path."""
        os.makedirs(dir_path, exist_ok=True)
        np.save(os.path.join(dir_path, 'mlp_W1.npy'), self.W1)
        np.save(os.path.join(dir_path, 'mlp_b1.npy'), self.b1)
        np.save(os.path.join(dir_path, 'mlp_W2.npy'), self.W2)
        np.save(os.path.join(dir_path, 'mlp_b2.npy'), self.b2)

    @staticmethod
    def load_weights(dir_path):
        """Load weights from .npy files and return a configured MLP instance."""
        W1 = np.load(os.path.join(dir_path, 'mlp_W1.npy'))
        b1 = np.load(os.path.join(dir_path, 'mlp_b1.npy'))
        W2 = np.load(os.path.join(dir_path, 'mlp_W2.npy'))
        b2 = np.load(os.path.join(dir_path, 'mlp_b2.npy'))

        D, H = W1.shape
        K = b2.shape[1]

        mlp = MLP(D, H, K)  # uses default hyperparams; caller can override after
        mlp.W1 = W1
        mlp.b1 = b1
        mlp.W2 = W2
        mlp.b2 = b2
        return mlp


def search_mlp_hyperparams(X_train, Y_train, X_val, Y_val,
                           hidden_sizes=None, lrs=None,
                           early_stop_patience=10):
    """
    Grid search over hidden sizes and learning rates.

    Returns: best_mlp, best_config (tuple of (H, lr))
    """
    if hidden_sizes is None:
        hidden_sizes = [64, 128, 256]
    if lrs is None:
        lrs = [0.01, 0.005]

    D = X_train.shape[1]
    K = Y_train.shape[1]
    best_mlp = None
    best_loss = float('inf')
    best_config = None

    for H in hidden_sizes:
        for lr in lrs:
            print(f"  训练 MLP: H={H}, lr={lr}")
            mlp = MLP(D, H, K, lr=lr)
            mlp.train(X_train, Y_train, X_val, Y_val,
                      early_stop_patience=early_stop_patience, verbose=False)
            if mlp.best_val_loss < best_loss:
                best_loss = mlp.best_val_loss
                best_mlp = mlp
                best_config = (H, lr)

    print(f"  MLP 最优: H={best_config[0]}, lr={best_config[1]}, val_loss={best_loss:.6f}")
    return best_mlp, best_config

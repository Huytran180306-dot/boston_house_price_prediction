"""Mạng nơ-ron nhiều lớp (MLP) bằng PyTorch cho bài toán hồi quy giá nhà.

* ``MLPNet``             – kiến trúc mạng (``torch.nn.Module``).
* ``TorchMLPRegressor``  – bọc MLPNet theo API scikit-learn (``fit`` / ``predict``) để dùng chung
  ``Pipeline``, ``GridSearchCV``, ``cross_validate``, ``permutation_importance`` với các mô hình
  truyền thống → so sánh công bằng trên cùng một quy trình.

Quá trình huấn luyện: DataLoader (mini-batch, xáo trộn) → Adam (+ L2 weight decay) → hàm mất mát
MSE/Huber → ReduceLROnPlateau giảm learning rate → Early stopping theo validation loss, khôi phục
trọng số tốt nhất.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ACTIVATIONS: dict[str, type[nn.Module]] = {
    "relu": nn.ReLU,
    "leaky_relu": nn.LeakyReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
}


class MLPNet(nn.Module):
    """Linear → [BatchNorm] → Activation → [Dropout] lặp lại cho mỗi lớp ẩn, cuối cùng Linear(…, 1)."""

    def __init__(
        self,
        input_dim: int,
        hidden_layers: Sequence[int] = (128, 64),
        activation: str = "relu",
        dropout: float = 0.1,
        batch_norm: bool = False,
    ) -> None:
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation phải là một trong {list(ACTIVATIONS)}")
        layers: list[nn.Module] = []
        prev = input_dim
        for width in hidden_layers:
            layers.append(nn.Linear(prev, int(width)))
            if batch_norm:
                layers.append(nn.BatchNorm1d(int(width)))
            layers.append(ACTIVATIONS[activation]())
            if dropout and dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            prev = int(width)
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
        self._init_weights(activation)

    def _init_weights(self, activation: str) -> None:
        nonlinearity = "relu" if activation in ("relu", "leaky_relu", "gelu") else "tanh"
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if nonlinearity == "relu":
                    nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TorchMLPRegressor(RegressorMixin, BaseEstimator):
    """MLP hồi quy viết bằng PyTorch, tương thích scikit-learn.

    Sau ``fit`` có các thuộc tính: ``model_`` (MLPNet), ``history_`` (loss/RMSE theo epoch),
    ``best_epoch_``, ``n_epochs_``, ``n_features_in_``.
    """

    def __init__(
        self,
        hidden_layers: Sequence[int] = (128, 64),
        activation: str = "relu",
        dropout: float = 0.1,
        batch_norm: bool = False,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        max_epochs: int = 500,
        patience: int = 40,
        val_fraction: float = 0.15,
        loss: str = "mse",
        scale_target: bool = True,
        random_state: int = 42,
        device: str = "cpu",
        verbose: int = 0,
    ) -> None:
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.dropout = dropout
        self.batch_norm = batch_norm
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.loss = loss
        self.scale_target = scale_target
        self.random_state = random_state
        self.device = device
        self.verbose = verbose

    # ------------------------------------------------------------------ helpers
    def _device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _criterion(self) -> nn.Module:
        if self.loss == "mse":
            return nn.MSELoss()
        if self.loss == "huber":
            return nn.HuberLoss(delta=1.0)
        raise ValueError("loss phải là 'mse' hoặc 'huber'")

    @staticmethod
    def _to_numpy(X: Any) -> np.ndarray:
        return np.asarray(X, dtype=np.float32)

    def _forward_numpy(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(X).to(self._device())
            return self.model_(tensor).cpu().numpy()

    # ---------------------------------------------------------------------- API
    def fit(self, X: Any, y: Any, X_val: Any = None, y_val: Any = None) -> TorchMLPRegressor:
        """Huấn luyện MLP. Nếu không truyền tập validation, tự tách ``val_fraction`` từ dữ liệu train."""
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X_arr = self._to_numpy(X)
        y_arr = self._to_numpy(y).ravel()
        if X_arr.ndim != 2:
            raise ValueError("X phải là mảng 2 chiều (n_samples, n_features)")
        self.n_features_in_ = X_arr.shape[1]

        if X_val is not None and y_val is not None:
            X_tr, y_tr = X_arr, y_arr
            X_va, y_va = self._to_numpy(X_val), self._to_numpy(y_val).ravel()
        elif self.val_fraction and self.val_fraction > 0:
            X_tr, X_va, y_tr, y_va = train_test_split(
                X_arr, y_arr, test_size=self.val_fraction, random_state=self.random_state
            )
        else:
            X_tr, y_tr, X_va, y_va = X_arr, y_arr, None, None

        # Chuẩn hoá biến mục tiêu → gradient ổn định hơn (đổi ngược khi dự đoán)
        if self.scale_target:
            self.y_mean_ = float(y_tr.mean())
            self.y_std_ = float(y_tr.std()) or 1.0
        else:
            self.y_mean_, self.y_std_ = 0.0, 1.0

        torch.manual_seed(self.random_state)
        device = self._device()
        self.model_ = MLPNet(
            input_dim=self.n_features_in_,
            hidden_layers=self.hidden_layers,
            activation=self.activation,
            dropout=self.dropout,
            batch_norm=self.batch_norm,
        ).to(device)

        def to_tensor(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)

        Xt, yt = to_tensor(X_tr), to_tensor((y_tr - self.y_mean_) / self.y_std_)
        generator = torch.Generator().manual_seed(self.random_state)
        loader = DataLoader(
            TensorDataset(Xt, yt),
            batch_size=int(self.batch_size),
            shuffle=True,
            generator=generator,
            drop_last=len(Xt) > int(self.batch_size) and self.batch_norm,
        )
        has_val = X_va is not None
        if has_val:
            Xv, yv = to_tensor(X_va), to_tensor((y_va - self.y_mean_) / self.y_std_)

        criterion = self._criterion()
        optimizer = torch.optim.Adam(
            self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(5, int(self.patience) // 3)
        )

        history: dict[str, list[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_rmse": [],
            "val_rmse": [],
            "lr": [],
        }
        best_val, best_epoch, wait = float("inf"), 0, 0
        best_state = copy.deepcopy(self.model_.state_dict())

        for epoch in range(1, int(self.max_epochs) + 1):
            self.model_.train()
            running, n_seen = 0.0, 0
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self.model_(xb), yb)
                loss.backward()
                optimizer.step()
                running += loss.item() * len(xb)
                n_seen += len(xb)
            train_loss = running / max(n_seen, 1)

            self.model_.eval()
            with torch.no_grad():
                train_mse = torch.mean((self.model_(Xt) - yt) ** 2).item()
                if has_val:
                    val_pred = self.model_(Xv)
                    val_loss = criterion(val_pred, yv).item()
                    val_mse = torch.mean((val_pred - yv) ** 2).item()
                else:
                    val_loss, val_mse = train_loss, train_mse

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_rmse"].append(float(np.sqrt(train_mse)) * self.y_std_)
            history["val_rmse"].append(float(np.sqrt(val_mse)) * self.y_std_)
            history["lr"].append(optimizer.param_groups[0]["lr"])
            scheduler.step(val_loss)

            if val_loss < best_val - 1e-6:
                best_val, best_epoch, wait = val_loss, epoch, 0
                best_state = copy.deepcopy(self.model_.state_dict())
            else:
                wait += 1

            if self.verbose and (epoch == 1 or epoch % 50 == 0):
                print(
                    f"Epoch {epoch:4d} | train RMSE {history['train_rmse'][-1]:.3f} "
                    f"| val RMSE {history['val_rmse'][-1]:.3f} | lr {history['lr'][-1]:.1e}"
                )
            if has_val and wait >= int(self.patience):
                break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        self.history_ = history
        self.best_epoch_ = best_epoch if has_val else int(self.max_epochs)
        self.n_epochs_ = len(history["train_loss"])
        self.n_parameters_ = int(sum(p.numel() for p in self.model_.parameters()))
        return self

    def predict(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "model_")
        X_arr = self._to_numpy(X)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X có {X_arr.shape[1]} đặc trưng, nhưng mô hình được huấn luyện với "
                f"{self.n_features_in_} đặc trưng"
            )
        preds = self._forward_numpy(X_arr).astype(np.float64)
        return preds * self.y_std_ + self.y_mean_

    # ------------------------------------------------------------ save / load
    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
        """Lưu checkpoint chuẩn PyTorch (state_dict + siêu tham số + thông số chuẩn hoá target)."""
        check_is_fitted(self, "model_")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model_.state_dict(),
                "params": self.get_params(),
                "n_features_in": self.n_features_in_,
                "y_mean": self.y_mean_,
                "y_std": self.y_std_,
                "best_epoch": self.best_epoch_,
                "history": self.history_,
                "extra": extra or {},
            },
            path,
        )
        return path

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> TorchMLPRegressor:
        """Khôi phục mô hình từ checkpoint đã lưu bằng ``save_checkpoint``."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        est = cls(**ckpt["params"])
        est.n_features_in_ = ckpt["n_features_in"]
        est.y_mean_, est.y_std_ = ckpt["y_mean"], ckpt["y_std"]
        est.best_epoch_ = ckpt["best_epoch"]
        est.history_ = ckpt["history"]
        est.n_epochs_ = len(est.history_["train_loss"])
        est.model_ = MLPNet(
            input_dim=est.n_features_in_,
            hidden_layers=est.hidden_layers,
            activation=est.activation,
            dropout=est.dropout,
            batch_norm=est.batch_norm,
        )
        est.model_.load_state_dict(ckpt["state_dict"])
        est.model_.to(est._device()).eval()
        est.n_parameters_ = int(sum(p.numel() for p in est.model_.parameters()))
        return est

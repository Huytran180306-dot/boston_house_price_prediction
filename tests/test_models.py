"""Kiểm thử mô hình MLP (PyTorch) và các mô hình truyền thống."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor

from src.models import MLPNet, TorchMLPRegressor, create_model, get_traditional_models


def test_mlpnet_output_shape():
    net = MLPNet(input_dim=13, hidden_layers=[16, 8], dropout=0.1)
    out = net(torch.randn(7, 13))
    assert out.shape == (7,)


def test_mlpnet_parameter_count():
    net = MLPNet(input_dim=3, hidden_layers=[4], dropout=0.0)
    # (3*4 + 4) + (4*1 + 1) = 21 tham số
    assert sum(p.numel() for p in net.parameters()) == 21


@pytest.mark.parametrize("activation", ["relu", "leaky_relu", "gelu", "tanh"])
def test_mlpnet_supports_activations(activation):
    net = MLPNet(input_dim=4, hidden_layers=[8], activation=activation, batch_norm=True)
    net.eval()
    assert net(torch.randn(3, 4)).shape == (3,)


def test_mlpnet_rejects_unknown_activation():
    with pytest.raises(ValueError):
        MLPNet(input_dim=4, activation="sigmoid_x")


def test_torch_mlp_learns_linear_relationship(linear_data):
    X, y = linear_data
    model = TorchMLPRegressor(hidden_layers=[32], max_epochs=150, patience=30, random_state=0)
    model.fit(X[:240], y[:240])
    assert r2_score(y[240:], model.predict(X[240:])) > 0.95
    assert model.best_epoch_ <= model.n_epochs_
    assert len(model.history_["val_rmse"]) == model.n_epochs_


def test_torch_mlp_is_reproducible(linear_data):
    X, y = linear_data
    params = dict(hidden_layers=[16], max_epochs=20, patience=5, random_state=123)
    p1 = TorchMLPRegressor(**params).fit(X, y).predict(X)
    p2 = TorchMLPRegressor(**params).fit(X, y).predict(X)
    np.testing.assert_allclose(p1, p2, rtol=1e-6)


def test_torch_mlp_is_sklearn_compatible(linear_data):
    X, y = linear_data
    model = TorchMLPRegressor(hidden_layers=[8, 4], max_epochs=5)
    cloned = clone(model)
    assert cloned.get_params()["hidden_layers"] == [8, 4]
    cloned.set_params(dropout=0.2)
    assert cloned.dropout == 0.2
    with pytest.raises(NotFittedError):
        cloned.predict(X)  # chưa fit


def test_torch_mlp_rejects_wrong_feature_count(linear_data):
    X, y = linear_data
    model = TorchMLPRegressor(hidden_layers=[8], max_epochs=3).fit(X, y)
    with pytest.raises(ValueError):
        model.predict(X[:, :3])


def test_torch_mlp_accepts_explicit_validation_set(linear_data):
    X, y = linear_data
    model = TorchMLPRegressor(hidden_layers=[8], max_epochs=10, patience=3)
    model.fit(X[:200], y[:200], X_val=X[200:], y_val=y[200:])
    assert model.n_epochs_ <= 10


def test_checkpoint_roundtrip(linear_data, tmp_path):
    X, y = linear_data
    model = TorchMLPRegressor(hidden_layers=[16, 8], max_epochs=15, random_state=1).fit(X, y)
    path = model.save_checkpoint(tmp_path / "mlp.pt")
    restored = TorchMLPRegressor.load_checkpoint(path)
    np.testing.assert_allclose(model.predict(X), restored.predict(X), rtol=1e-6)
    assert restored.best_epoch_ == model.best_epoch_


def test_traditional_models_registry():
    models = get_traditional_models()
    assert isinstance(models["linear_regression"], LinearRegression)
    assert isinstance(models["decision_tree"], DecisionTreeRegressor)
    assert isinstance(models["random_forest"], RandomForestRegressor)
    assert isinstance(create_model("mlp", {"max_epochs": 3}), TorchMLPRegressor)
    with pytest.raises(ValueError):
        create_model("svm")

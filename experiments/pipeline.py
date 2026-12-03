"""Reproducible preprocessing and training helpers."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from dataset import Dataset  # noqa: E402
from mlp import Model  # noqa: E402


@dataclass(frozen=True)
class Config:
    experiment_id: str = "smoke"
    seed: int = 42
    activation: str = "tanh"
    hidden_width: int = 64
    total_hidden_layers: int = 2
    learning_rate: float = 0.01
    batch_size: int = 32
    epochs: int = 600
    pca_components: int | None = None
    initialization: str = "xavier"
    schedule: bool = False


def one_hot(y, classes=10):
    out = np.zeros((len(y), classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def split_official_train(X, y, seed=2026):
    return train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)


def fit_preprocessor(X_train, pca_components=None, seed=42):
    scaler = StandardScaler().fit(X_train)
    scaled = scaler.transform(X_train)
    pca = None
    if pca_components is not None:
        pca = PCA(n_components=pca_components, random_state=seed).fit(scaled)
    return scaler, pca


def transform(X, scaler, pca):
    scaled = scaler.transform(X)
    return pca.transform(scaled) if pca is not None else scaled


def accuracy(model, X, y):
    return float(np.mean(model.predict(X) == y))


def train_model(X_train, y_train, X_eval, y_eval, config, checkpoints=()):
    model = Model(X_train.shape[1], config.hidden_width, 10,
                  total_hidden_layers=config.total_hidden_layers,
                  activation=config.activation, initialization=config.initialization,
                  seed=config.seed)
    Y = one_hot(y_train)
    rng = np.random.default_rng(config.seed)
    history, checkpoint_metrics = [], {}
    start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        order = rng.permutation(len(X_train))
        lr = config.learning_rate
        if config.schedule:
            lr *= 0.5 ** sum(epoch > config.epochs * f for f in (0.25, 0.5, 0.8, 0.9))
        for first in range(0, len(order), config.batch_size):
            idx = order[first:first + config.batch_size]
            p = model.forward(X_train[idx], train=True)
            model.backward(p, Y[idx])
            model.update(lr)
        if epoch == 1 or epoch == config.epochs or epoch % 10 == 0 or epoch in checkpoints:
            row = {"epoch": epoch, "loss": model.cross_entropy_loss(model.forward(X_train), Y),
                   "training_accuracy": accuracy(model, X_train, y_train),
                   "validation_accuracy": accuracy(model, X_eval, y_eval) if X_eval is not None else None}
            history.append(row)
            if epoch in checkpoints:
                checkpoint_metrics[epoch] = {**row, "training_time_seconds": time.perf_counter() - start}
    elapsed = time.perf_counter() - start
    result = {**asdict(config), "input_dimension": X_train.shape[1],
              "parameter_count": model.parameter_count,
              "training_accuracy": accuracy(model, X_train, y_train),
              "validation_accuracy": accuracy(model, X_eval, y_eval) if X_eval is not None else None,
              "final_loss": model.cross_entropy_loss(model.forward(X_train), Y),
              "training_time_seconds": elapsed, "status": "completed"}
    return model, result, history, checkpoint_metrics


def load_data():
    data = Dataset(str(ROOT / "celeba"))
    X_train, y_train = data.get_train_data()
    X_test, y_test = data.get_test_data()
    return data, X_train.astype(float), y_train, X_test.astype(float), y_test


def save_model(path, model, scaler, pca, config):
    payload = {f"W{i}": layer.W for i, layer in enumerate(model.layers)}
    payload.update(scaler_mean=scaler.mean_, scaler_scale=scaler.scale_,
                   config=np.array(json.dumps(asdict(config))))
    if pca is not None:
        payload.update(pca_components=pca.components_, pca_mean=pca.mean_)
    np.savez_compressed(path, **payload)

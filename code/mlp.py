"""Manually implemented NumPy multilayer perceptron.

The public Layer/Model structure follows the supplied starter code. Gradients
correspond to a mean cross-entropy loss: normalization occurs exactly once in
Model.softmax_backward.
"""
from __future__ import annotations

import numpy as np


class Layer:
    def __init__(self, input_dim, output_dim, act, bias=True,
                 initialization="zeros", rng=None):
        if act not in {"sigmoid", "tanh", "relu", "none"}:
            raise ValueError(f"Unsupported activation: {act}")
        if initialization not in {"zeros", "xavier", "he"}:
            raise ValueError(f"Unsupported initialization: {initialization}")
        self.bias = bool(bias)
        self.input = input_dim + int(self.bias)
        self.output = output_dim
        self.act = act
        rng = np.random.default_rng() if rng is None else rng
        self.W = np.zeros((self.input, output_dim), dtype=np.float64)
        if initialization != "zeros":
            scale = (np.sqrt(2.0 / input_dim) if initialization == "he"
                     else np.sqrt(2.0 / (input_dim + output_dim)))
            self.W[:input_dim] = rng.normal(0.0, scale, (input_dim, output_dim))
        self.grad_W = None

    def __call__(self, x, train=False):
        return self.forward(x, train)

    def forward(self, x, train=False):
        x = np.asarray(x, dtype=np.float64)
        expected = self.input - int(self.bias)
        if x.ndim != 2 or x.shape[1] != expected:
            raise ValueError(f"Expected (batch, {expected}), got {x.shape}")
        x_aug = np.concatenate((x, np.ones((x.shape[0], 1))), axis=1) if self.bias else x
        z = x_aug @ self.W
        if self.act == "sigmoid":
            o = np.empty_like(z)
            positive = z >= 0
            o[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
            ez = np.exp(z[~positive])
            o[~positive] = ez / (1.0 + ez)
        elif self.act == "tanh":
            o = np.tanh(z)
        elif self.act == "relu":
            o = np.maximum(z, 0.0)
        else:
            o = z
        if train:
            self.x, self.z, self.o = x_aug, z, o
        return o

    def backward(self, grad_o):
        if not hasattr(self, "x"):
            raise RuntimeError("forward(..., train=True) must precede backward")
        grad_o = np.asarray(grad_o, dtype=np.float64)
        if self.act == "sigmoid":
            grad_y = grad_o * self.o * (1.0 - self.o)
        elif self.act == "tanh":
            grad_y = grad_o * (1.0 - self.o ** 2)
        elif self.act == "relu":
            grad_y = grad_o * (self.z > 0.0)
        else:
            grad_y = grad_o
        self.grad_W = self.x.T @ grad_y
        grad_x = grad_y @ self.W.T
        return grad_x[:, :-1] if self.bias else grad_x

    def update(self, lr):
        if self.grad_W is None:
            raise RuntimeError("backward must precede update")
        self.W -= float(lr) * self.grad_W


class Model:
    def __init__(self, input_dim, hidden_dim, out_dim, hidden_layers=1,
                 activation="sigmoid", initialization="zeros", seed=None,
                 total_hidden_layers=None):
        # Starter compatibility: hidden_layers counts layers after input_layer.
        total = hidden_layers + 1 if total_hidden_layers is None else total_hidden_layers
        if total < 1:
            raise ValueError("At least one hidden layer is required")
        rng = np.random.default_rng(seed)
        hidden_init = "he" if activation == "relu" and initialization == "xavier" else initialization
        self.input_layer = Layer(input_dim, hidden_dim, activation, True, hidden_init, rng)
        self.hidden_layers = [Layer(hidden_dim, hidden_dim, activation, True, hidden_init, rng)
                              for _ in range(total - 1)]
        self.output_layer = Layer(hidden_dim, out_dim, "none", True, initialization, rng)
        self.total_hidden_layers = total

    @property
    def layers(self):
        return [self.input_layer, *self.hidden_layers, self.output_layer]

    @property
    def parameter_count(self):
        return int(sum(layer.W.size for layer in self.layers))

    def __call__(self, x, train=False):
        return self.forward(x, train)

    @staticmethod
    def cross_entropy_loss(p, Y):
        return float(-np.sum(Y * np.log(np.clip(p, 1e-15, 1.0))) / p.shape[0])

    @staticmethod
    def softmax(logit):
        logits = np.asarray(logit, dtype=np.float64)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exponent = np.exp(shifted)
        return exponent / np.sum(exponent, axis=1, keepdims=True)

    @staticmethod
    def softmax_backward(p, Y):
        return (p - Y) / p.shape[0]

    def forward(self, x, train=False):
        h = self.input_layer(x, train)
        for layer in self.hidden_layers:
            h = layer(h, train)
        return self.softmax(self.output_layer(h, train))

    def backward(self, p, Y):
        grad = self.output_layer.backward(self.softmax_backward(p, Y))
        for layer in reversed(self.hidden_layers):
            grad = layer.backward(grad)
        return self.input_layer.backward(grad)

    def update(self, lr):
        for layer in self.layers:
            layer.update(lr)

    def predict(self, x):
        return np.argmax(self.forward(x), axis=1)

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "code")]
from mlp import Layer, Model
from experiments.pipeline import Config, fit_preprocessor, load_data, split_official_train, train_model, transform


class LayerTests(unittest.TestCase):
    def test_shapes_bias_and_activations(self):
        x = np.array([[-2., 1., 3.], [1., 0., -1.]])
        for bias in (False, True):
            for act in ("sigmoid", "tanh", "relu", "none"):
                layer = Layer(3, 4, act, bias, "xavier", np.random.default_rng(1))
                self.assertEqual(layer.forward(x, True).shape, (2, 4))
                self.assertEqual(layer.backward(np.ones((2, 4))).shape, (2, 3))

    def test_finite_difference_weight_and_input_gradients(self):
        rng = np.random.default_rng(3)
        for act in ("sigmoid", "tanh", "relu", "none"):
            layer = Layer(3, 2, act, True, "xavier", rng)
            x = rng.normal(size=(4, 3)) + (0.2 if act == "relu" else 0)
            upstream = rng.normal(size=(4, 2))
            layer.forward(x, True)
            dx = layer.backward(upstream)
            dw = layer.grad_W.copy()
            eps = 1e-6
            for ij in [(0, 0), (2, 1), (3, 0)]:
                old = layer.W[ij]
                layer.W[ij] = old + eps
                plus = np.sum(layer.forward(x) * upstream)
                layer.W[ij] = old - eps
                minus = np.sum(layer.forward(x) * upstream)
                layer.W[ij] = old
                self.assertAlmostEqual(dw[ij], (plus-minus)/(2*eps), places=5)
            old = x[1, 2]
            x[1, 2] = old + eps; plus = np.sum(layer.forward(x) * upstream)
            x[1, 2] = old - eps; minus = np.sum(layer.forward(x) * upstream)
            x[1, 2] = old
            self.assertAlmostEqual(dx[1, 2], (plus-minus)/(2*eps), places=5)


class ModelTests(unittest.TestCase):
    def test_softmax_stability_and_loss(self):
        p = Model.softmax(np.array([[10000., 9999., -10000.], [-1e9, -1e9, -1e9]]))
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        self.assertTrue(np.isfinite(Model.cross_entropy_loss(p, np.eye(3)[[0, 1]])))

    def test_mean_gradient_normalization(self):
        p = np.array([[.7, .3], [.2, .8]])
        y = np.eye(2)
        np.testing.assert_allclose(Model.softmax_backward(p, y), (p-y)/2)

    def test_end_to_end_mean_loss_gradient(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(5, 3))
        y = np.eye(4)[[0, 1, 2, 3, 0]]
        model = Model(3, 4, 4, activation="tanh", initialization="xavier", seed=11)
        dx = model.backward(model.forward(x, train=True), y)

        def finite_difference(array, index):
            eps = 1e-6
            original = array[index]
            array[index] = original + eps
            plus = model.cross_entropy_loss(model.forward(x), y)
            array[index] = original - eps
            minus = model.cross_entropy_loss(model.forward(x), y)
            array[index] = original
            return (plus - minus) / (2 * eps)

        for layer in model.layers:
            for index in np.ndindex(layer.W.shape):
                self.assertAlmostEqual(layer.grad_W[index], finite_difference(layer.W, index), places=7)
        for index in np.ndindex(x.shape):
            self.assertAlmostEqual(dx[index], finite_difference(x, index), places=7)

    def test_reproducibility_and_arbitrary_final_batch(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(23, 4)); y = (X[:, 0] > 0).astype(int)
        # Ten-class output remains valid even when only two labels are used.
        cfg = Config(epochs=20, batch_size=7, hidden_width=8, total_hidden_layers=1)
        m1, r1, _, _ = train_model(X, y, X, y, cfg)
        m2, r2, _, _ = train_model(X, y, X, y, cfg)
        for a, b in zip(m1.layers, m2.layers): np.testing.assert_array_equal(a.W, b.W)
        self.assertEqual(r1["validation_accuracy"], r2["validation_accuracy"])

    def test_synthetic_learning(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(100, 2)); y = (X[:, 0] + X[:, 1] > 0).astype(int)
        cfg = Config(epochs=150, batch_size=16, hidden_width=12, total_hidden_layers=1, learning_rate=.05)
        _, result, _, _ = train_model(X, y, X, y, cfg)
        self.assertGreater(result["training_accuracy"], .9)


class DataTests(unittest.TestCase):
    def test_partition_and_preprocessing_no_leakage(self):
        data, X, y, Xt, yt = load_data()
        self.assertEqual((X.shape, Xt.shape), ((250, 40), (50, 40)))
        self.assertEqual(set(data.train_indices) & set(data.test_indices), set())
        Xa, Xv, ya, yv = split_official_train(X, y)
        scaler, pca = fit_preprocessor(Xa, 5)
        np.testing.assert_allclose(scaler.mean_, Xa.mean(axis=0))
        self.assertFalse(np.allclose(scaler.mean_, X.mean(axis=0)))
        self.assertEqual(transform(Xv, scaler, pca).shape, (50, 5))


if __name__ == "__main__":
    unittest.main()

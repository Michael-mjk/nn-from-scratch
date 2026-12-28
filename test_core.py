"""Run with:  python tests/test_core.py   (or: pytest tests)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from nn_core import MLP, gradient_check
import data


def test_forward_matches_manual():
    for act in ("relu", "sigmoid", "tanh", "leaky_relu"):
        for out in ("linear", "softmax"):
            net = MLP([3, 4, 5, 2], act, out, seed=1)
            x = [0.5, -1.2, 2.0]
            vec, cache = net.forward(x)
            manual = net.forward_manual(x)
            assert np.allclose(vec[0], manual[-1]["a"]), (act, out)
            for l in range(net.n_layers):
                assert np.allclose(cache["Z"][l][0], manual[l]["z"])


def test_gradient_check_all_activations():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 3))
    for act in ("relu", "sigmoid", "tanh", "leaky_relu"):
        net = MLP([3, 5, 4, 1], act, "linear", seed=2)
        _, err = gradient_check(net, X, rng.normal(size=(6, 1)), l1=0.01, l2=0.05)
        assert err < 1e-5, (act, "linear", err)
        net = MLP([3, 5, 4, 3], act, "softmax", seed=2)
        _, err = gradient_check(net, X, rng.integers(0, 3, 6), l1=0.01, l2=0.05)
        assert err < 1e-5, (act, "softmax", err)


def test_training_reduces_cost():
    X, y = data.regression_data()
    net = MLP([1, 10, 10, 1], "tanh", "linear", seed=0)
    h = net.fit(X, y, epochs=300, lr=0.1)
    assert h["train_loss"][-1] < 0.5 * h["train_loss"][0]


def test_regularisation_shrinks_weights():
    Xtr, ytr, Xva, yva = data.overfit_data()
    norms = []
    for l2 in (0.0, 0.1):
        net = MLP([2, 32, 32, 2], "tanh", "softmax", seed=0)
        net.fit(Xtr, ytr, Xva, yva, epochs=300, lr=0.1, l2=l2)
        norms.append(sum(np.sum(W ** 2) for W in net.W))
    assert norms[1] < norms[0]


def test_early_stopping_stops_and_restores():
    d = data.load_classification("breast_cancer")
    net = MLP([30, 16, 8, 2], "relu", "softmax", seed=0)
    h = net.fit(d["X_train"], d["y_train"], d["X_val"], d["y_val"], epochs=500, lr=0.01,
                optimizer="adam", batch_size=32, early_stopping=True, patience=10)
    assert h["stopped_epoch"] is not None and h["stopped_epoch"] < 500
    assert net.accuracy(d["X_test"], d["y_test"]) > 0.9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)

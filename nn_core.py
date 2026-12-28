"""
nn_core.py - A small neural-network library written from scratch with NumPy.

Everything the four project sections need lives here:

  Section 1  forward propagation  (MLP.forward, MLP.forward_manual)
  Section 2  loss, backprop, gradient check, update rule
             (MLP.cost, MLP.backward, gradient_check, MLP.fit)
  Section 3  L1 / L2 penalties, weight decay, dropout
  Section 4  validation, early stopping, accuracy, confusion matrix

Conventions
-----------
* Data is stored as rows: X has shape (m, n_features), m = number of examples.
* Layer l computes   Z = A_prev @ W + b     (multiply-add)
                     A = activation(Z)
* Output layer is either "linear" (regression, MSE) or "softmax"
  (classification, cross-entropy). Softmax labels are integer class ids.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------
# Activation functions and their derivatives.
# Each derivative takes (z, a) where a = f(z), so we never recompute f.
# --------------------------------------------------------------------------

def relu(z):
    return np.maximum(0.0, z)


def relu_d(z, a):
    return (z > 0).astype(float)


def leaky_relu(z):
    return np.where(z > 0, z, 0.01 * z)


def leaky_relu_d(z, a):
    return np.where(z > 0, 1.0, 0.01)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def sigmoid_d(z, a):
    return a * (1.0 - a)


def tanh(z):
    return np.tanh(z)


def tanh_d(z, a):
    return 1.0 - a ** 2


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


ACTIVATIONS = {
    "relu": (relu, relu_d),
    "leaky_relu": (leaky_relu, leaky_relu_d),
    "sigmoid": (sigmoid, sigmoid_d),
    "tanh": (tanh, tanh_d),
}

ACTIVATION_FORMULAS = {
    "relu": "max(0, z)",
    "leaky_relu": "z if z > 0 else 0.01·z",
    "sigmoid": "1 / (1 + e^(-z))",
    "tanh": "(e^z - e^-z) / (e^z + e^-z)",
}


# --------------------------------------------------------------------------
# The network
# --------------------------------------------------------------------------

class MLP:
    """Fully-connected network with any number of hidden layers."""

    def __init__(self, sizes, activation="relu", output="linear", seed=0):
        if len(sizes) < 3:
            raise ValueError("Need at least one hidden layer (3 sizes).")
        if output not in ("linear", "softmax"):
            raise ValueError("output must be 'linear' or 'softmax'")
        self.sizes = [int(s) for s in sizes]
        self.activation = activation
        self.act, self.act_d = ACTIVATIONS[activation]
        self.output = output
        self.seed = seed

        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for n_in, n_out in zip(self.sizes[:-1], self.sizes[1:]):
            # He init for ReLU-like, Xavier-like otherwise
            scale = np.sqrt(2.0 / n_in) if activation in ("relu", "leaky_relu") else np.sqrt(1.0 / n_in)
            self.W.append(rng.normal(0.0, scale, size=(n_in, n_out)))
            self.b.append(np.zeros((1, n_out)))
        self._drop_rng = np.random.default_rng(seed + 12345)

    # -- helpers -----------------------------------------------------------
    @property
    def n_layers(self):
        return len(self.W)

    def n_params(self):
        return sum(w.size for w in self.W) + sum(b.size for b in self.b)

    def get_weights(self):
        return [w.copy() for w in self.W], [b.copy() for b in self.b]

    def set_weights(self, weights):
        self.W = [w.copy() for w in weights[0]]
        self.b = [b.copy() for b in weights[1]]

    # -- Section 1: forward propagation ------------------------------------
    def forward(self, X, training=False, dropout=0.0):
        """Vectorised forward pass. Returns (output, cache).

        cache["Z"][l]  pre-activation of layer l      (multiply-add result)
        cache["H"][l]  activation of hidden layer l   (before dropout)
        cache["A"][l]  input of layer l (A[0] = X, later ones after dropout)
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        L = self.n_layers
        cache = {"A": [X], "Z": [], "H": [], "masks": []}
        A = X
        for l in range(L):
            Z = A @ self.W[l] + self.b[l]
            cache["Z"].append(Z)
            if l < L - 1:
                H = self.act(Z)
                cache["H"].append(H)
                A = H
                mask = None
                if training and dropout > 0.0:
                    keep = 1.0 - dropout
                    mask = (self._drop_rng.random(A.shape) < keep) / keep  # inverted dropout
                    A = A * mask
                cache["masks"].append(mask)
            else:
                A = softmax(Z) if self.output == "softmax" else Z
            cache["A"].append(A)
        return A, cache

    def forward_manual(self, x):
        """The same forward pass with plain Python loops (explicit multiply-add).

        Used to prove that the vectorised version does exactly what the
        hand calculation does. x is a 1-D list of inputs.
        """
        a = [float(v) for v in x]
        layers = []
        for l in range(self.n_layers):
            n_in, n_out = self.W[l].shape
            z = []
            for j in range(n_out):
                s = 0.0
                for i in range(n_in):
                    s += a[i] * self.W[l][i, j]      # multiply ...
                s += self.b[l][0, j]                 # ... add
                z.append(s)
            if l < self.n_layers - 1:
                out = [float(self.act(np.array([v]))[0]) for v in z]
            elif self.output == "softmax":
                mx = max(z)
                ex = [np.exp(v - mx) for v in z]
                out = [v / sum(ex) for v in ex]
            else:
                out = z
            layers.append({"z": z, "a": out})
            a = out
        return layers

    def predict(self, X):
        out, _ = self.forward(X)
        return out.argmax(axis=1) if self.output == "softmax" else out

    def predict_proba(self, X):
        out, _ = self.forward(X)
        return out

    # -- Section 2: loss and cost --------------------------------------------
    def example_loss(self, y_hat, y):
        """Loss of ONE example.
        linear : 1/2 * sum_k (y_hat_k - y_k)^2
        softmax: -log(p_true_class)
        """
        y_hat = np.atleast_2d(y_hat)
        if self.output == "softmax":
            return float(-np.log(y_hat[0, int(np.ravel(y)[0])] + 1e-12))
        y = np.atleast_2d(np.asarray(y, dtype=float))
        return float(0.5 * np.sum((y_hat - y) ** 2))

    def data_loss(self, Y_hat, Y):
        """Cost over a dataset = mean of the per-example losses."""
        m = Y_hat.shape[0]
        if self.output == "softmax":
            p = Y_hat[np.arange(m), Y.astype(int)]
            return float(-np.mean(np.log(p + 1e-12)))
        Y = np.asarray(Y, dtype=float).reshape(Y_hat.shape)
        return float(0.5 * np.sum((Y_hat - Y) ** 2) / m)

    def penalty(self, l1=0.0, l2=0.0):
        """Regularisation term: l1 * sum|W|  +  (l2/2) * sum W^2  (biases excluded)."""
        p = 0.0
        for W in self.W:
            if l1:
                p += l1 * np.abs(W).sum()
            if l2:
                p += 0.5 * l2 * np.sum(W ** 2)
        return float(p)

    def cost(self, X, Y, l1=0.0, l2=0.0):
        out, _ = self.forward(X)
        return self.data_loss(out, Y) + self.penalty(l1, l2)

    def accuracy(self, X, Y):
        return float(np.mean(self.predict(X) == Y))

    # -- Section 2: backpropagation ------------------------------------------
    def backward(self, cache, Y, l1=0.0, l2=0.0):
        """Backpropagation. Returns gradients (dW list, db list) of the COST,
        including the L1 / L2 penalty terms."""
        L = self.n_layers
        A_out = cache["A"][-1]
        m = A_out.shape[0]

        if self.output == "softmax":
            dZ = A_out.copy()
            dZ[np.arange(m), Y.astype(int)] -= 1.0       # p - onehot(y)
            dZ /= m
        else:
            Y = np.asarray(Y, dtype=float).reshape(A_out.shape)
            dZ = (A_out - Y) / m

        dW, db = [None] * L, [None] * L
        for l in range(L - 1, -1, -1):
            dW[l] = cache["A"][l].T @ dZ
            if l2:
                dW[l] = dW[l] + l2 * self.W[l]
            if l1:
                dW[l] = dW[l] + l1 * np.sign(self.W[l])
            db[l] = dZ.sum(axis=0, keepdims=True)
            if l > 0:
                dA = dZ @ self.W[l].T
                mask = cache["masks"][l - 1]
                if mask is not None:
                    dA = dA * mask
                dZ = dA * self.act_d(cache["Z"][l - 1], cache["H"][l - 1])
        return dW, db

    # -- Sections 2-4: training loop -----------------------------------------
    def fit(self, X, Y, X_val=None, Y_val=None, epochs=200, lr=0.1,
            batch_size=None, optimizer="sgd", l1=0.0, l2=0.0, weight_decay=0.0,
            dropout=0.0, early_stopping=False, patience=20, min_delta=0.0,
            restore_best=True, seed=0):
        """Train with (mini-batch) gradient descent.

        Update rule (plain gradient descent):   W <- W - lr * dJ/dW
        Weight decay (decoupled):               W <- W * (1 - lr * weight_decay)
        Returns a history dict. Losses in the history are the *data* loss
        (no penalty, no dropout) so that curves are comparable between runs.
        """
        X = np.asarray(X, dtype=float)
        Y = np.asarray(Y)
        has_val = X_val is not None
        m = X.shape[0]
        batch_size = m if (batch_size is None or batch_size >= m) else int(batch_size)
        rng = np.random.default_rng(seed)
        classify = self.output == "softmax"

        hist = {"train_loss": [], "val_loss": [], "cost": [],
                "train_acc": [], "val_acc": [],
                "best_epoch": None, "stopped_epoch": None, "diverged": False}

        # Adam state
        params = self.W + self.b
        mom = [np.zeros_like(p) for p in params]
        vel = [np.zeros_like(p) for p in params]
        step = 0
        best_val, best_w, wait = np.inf, None, 0

        def record():
            out_tr, _ = self.forward(X)
            tl = self.data_loss(out_tr, Y)
            hist["train_loss"].append(tl)
            hist["cost"].append(tl + self.penalty(l1, l2))
            if classify:
                hist["train_acc"].append(float(np.mean(out_tr.argmax(1) == Y)))
            if has_val:
                out_v, _ = self.forward(X_val)
                hist["val_loss"].append(self.data_loss(out_v, Y_val))
                if classify:
                    hist["val_acc"].append(float(np.mean(out_v.argmax(1) == Y_val)))

        with np.errstate(all="ignore"):
            record()                      # epoch 0 = before training
            for epoch in range(1, epochs + 1):
                order = rng.permutation(m) if batch_size < m else np.arange(m)
                for s in range(0, m, batch_size):
                    idx = order[s:s + batch_size]
                    out, cache = self.forward(X[idx], training=True, dropout=dropout)
                    dW, db = self.backward(cache, Y[idx], l1, l2)
                    grads = dW + db
                    step += 1
                    if optimizer == "adam":
                        b1, b2, eps = 0.9, 0.999, 1e-8
                        for k, g in enumerate(grads):
                            mom[k] = b1 * mom[k] + (1 - b1) * g
                            vel[k] = b2 * vel[k] + (1 - b2) * g * g
                            mh = mom[k] / (1 - b1 ** step)
                            vh = vel[k] / (1 - b2 ** step)
                            params[k] -= lr * mh / (np.sqrt(vh) + eps)
                    else:                  # plain gradient descent
                        for k, g in enumerate(grads):
                            params[k] -= lr * g
                    if weight_decay:
                        for W in self.W:   # weights only, not biases
                            W *= (1.0 - lr * weight_decay)

                record()
                if not np.isfinite(hist["cost"][-1]):
                    hist["diverged"] = True
                    break

                if early_stopping and has_val:
                    v = hist["val_loss"][-1]
                    if v < best_val - min_delta:
                        best_val, wait = v, 0
                        best_w = self.get_weights()
                        hist["best_epoch"] = epoch
                    else:
                        wait += 1
                        if wait >= patience:
                            hist["stopped_epoch"] = epoch
                            break

        if early_stopping and has_val and restore_best and best_w is not None:
            self.set_weights(best_w)
        if has_val and hist["best_epoch"] is None and hist["val_loss"]:
            hist["best_epoch"] = int(np.nanargmin(hist["val_loss"]))
        return hist


# --------------------------------------------------------------------------
# Numerical gradient check (Section 2)
# --------------------------------------------------------------------------

def gradient_check(model: MLP, X, Y, l1=0.0, l2=0.0, eps=1e-5):
    """Compare backprop gradients with centred finite differences.

        numeric = (J(w + eps) - J(w - eps)) / (2 * eps)
        rel_err = |analytic - numeric| / max(|analytic| + |numeric|, 1e-12)

    Returns (rows, max_rel_err) where rows is a list of dicts, one per parameter.
    """
    _, cache = model.forward(X)
    dW, db = model.backward(cache, Y, l1, l2)
    rows = []
    for l in range(model.n_layers):
        for kind, arr, grad in (("W", model.W[l], dW[l]), ("b", model.b[l], db[l])):
            for idx in np.ndindex(arr.shape):
                old = arr[idx]
                arr[idx] = old + eps
                jp = model.cost(X, Y, l1, l2)
                arr[idx] = old - eps
                jm = model.cost(X, Y, l1, l2)
                arr[idx] = old
                num = (jp - jm) / (2 * eps)
                ana = grad[idx]
                rel = abs(ana - num) / max(abs(ana) + abs(num), 1e-12)
                rows.append({"parameter": f"{kind}{l + 1}[{','.join(map(str, idx))}]",
                             "analytic": float(ana), "numeric": float(num),
                             "rel_error": float(rel)})
    return rows, max(r["rel_error"] for r in rows)

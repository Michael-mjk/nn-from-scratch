"""Datasets used by the application (all generated locally - no downloads)."""
from __future__ import annotations

import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def regression_data(n=120, noise=0.15, seed=0):
    """1-D regression: y = sin(x) + noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3, 3, size=(n, 1))
    y = np.sin(x) + rng.normal(0, noise, size=x.shape)
    return x, y


def moons_data(n=200, noise=0.2, seed=0):
    X, y = datasets.make_moons(n_samples=n, noise=noise, random_state=seed)
    return X, y


def overfit_data(n_train=40, n_val=300, noise=0.35, seed=0):
    """Small noisy training set + large validation set from the same
    distribution -> a big network memorises the noise (overfits)."""
    Xtr, ytr = datasets.make_moons(n_samples=n_train, noise=noise, random_state=seed)
    Xva, yva = datasets.make_moons(n_samples=n_val, noise=noise, random_state=seed + 100)
    return Xtr, ytr, Xva, yva


CLASSIFICATION_DATASETS = {
    "Breast cancer (2 classes, 30 features)": "breast_cancer",
    "Wine (3 classes, 13 features)": "wine",
    "Iris (3 classes, 4 features)": "iris",
    "Digits 8x8 (10 classes, 64 features)": "digits",
}


def load_classification(name_key, seed=0):
    """Load a dataset and split it 60 / 20 / 20 (train / validation / test),
    stratified. The scaler is fitted on the training set only."""
    loaders = {
        "breast_cancer": datasets.load_breast_cancer,
        "wine": datasets.load_wine,
        "iris": datasets.load_iris,
        "digits": datasets.load_digits,
    }
    d = loaders[name_key]()
    X, y = d.data.astype(float), d.target
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=seed)
    scaler = StandardScaler().fit(X_tr)
    return {
        "X_train": scaler.transform(X_tr), "y_train": y_tr,
        "X_val": scaler.transform(X_va), "y_val": y_va,
        "X_test": scaler.transform(X_te), "y_test": y_te,
        "X_test_raw": X_te,
        "scaler": scaler,
        "feature_names": list(d.feature_names) if hasattr(d, "feature_names") else [f"x{i}" for i in range(X.shape[1])],
        "class_names": [str(c) for c in d.target_names] if name_key != "digits" else [str(i) for i in range(10)],
        "images": d.images if name_key == "digits" else None,
        "name": name_key,
    }

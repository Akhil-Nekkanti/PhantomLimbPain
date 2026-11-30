"""Classifiers and their small hyperparameter grids."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import SEED


class TorchMLP(ClassifierMixin, BaseEstimator):
    """Small one-hidden-layer network with a scikit-learn interface (binary only)."""

    def __init__(self, hidden=16, epochs=200, lr=1e-2, weight_decay=1e-2, seed=SEED):
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed

    def fit(self, X, y):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        self.classes_ = np.unique(y)
        target = torch.tensor((np.asarray(y) == self.classes_[1]), dtype=torch.float32)
        X_t = torch.tensor(np.asarray(X), dtype=torch.float32)
        self.net_ = nn.Sequential(
            nn.Linear(X_t.shape[1], self.hidden), nn.ReLU(), nn.Linear(self.hidden, 1)
        )
        # Weight the positive class so the minority group is not ignored.
        n_pos = target.sum().clamp(min=1)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=(len(target) - n_pos) / n_pos)
        opt = torch.optim.Adam(
            self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        for _ in range(self.epochs):
            opt.zero_grad()
            loss_fn(self.net_(X_t).squeeze(1), target).backward()
            opt.step()
        return self

    def predict_proba(self, X):
        import torch

        with torch.no_grad():
            logits = self.net_(torch.tensor(np.asarray(X), dtype=torch.float32))
            p = torch.sigmoid(logits).squeeze(1).numpy()
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


# name -> (estimator, param grid for tuning)
def _registry() -> dict:
    return {
        "logreg": (
            LogisticRegression(class_weight="balanced", max_iter=2000),
            {"clf__C": [0.01, 0.1, 1.0]},
        ),
        "knn": (KNeighborsClassifier(), {"clf__n_neighbors": [3, 5, 7]}),
        "svm": (
            SVC(class_weight="balanced"),  # scored via decision_function
            {"clf__C": [0.1, 1.0, 10.0]},
        ),
        "rf": (
            RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=SEED
            ),
            {"clf__max_depth": [3, None]},
        ),
        "mlp": (TorchMLP(), {"clf__hidden": [8, 16]}),
    }


MODEL_NAMES = list(_registry())


def make_pipeline(name: str, pca: int | None = None) -> tuple[Pipeline, dict]:
    """Impute -> scale -> (optional PCA) -> classifier, plus its tuning grid."""
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}; choose from {MODEL_NAMES}")
    clf, grid = _registry()[name]
    steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=pca, random_state=SEED)))
    steps.append(("clf", clf))
    return Pipeline(steps), grid

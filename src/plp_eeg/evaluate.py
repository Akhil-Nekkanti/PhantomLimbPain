"""Leave-one-subject-out evaluation and permutation testing.

Rows of the feature table may be recordings or epochs. Splits are always by
subject, and row-level probabilities are averaged into one prediction per
subject before scoring, so a subject is never in both train and test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, StratifiedGroupKFold

from .config import META_COLS, SEED
from .models import make_pipeline

# task name -> (label column, optional filter on participants)
TASKS = {
    "plp_vs_noplp": ("Pain", None),  # 13 vs 25 (main task)
    "amputee_vs_control": ("Amputee", None),  # 19 vs 19
    "plp_within_amputees": ("Pain", "Amputee == 1"),  # 13 vs 6, interpret with care
}


def build_dataset(
    features: pd.DataFrame,
    participants: pd.DataFrame,
    task: str,
    condition: str = "both",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return X, y, groups (subject per row) and feature names for a task."""
    label_col, query = TASKS[task]
    features = features.assign(subject=features["subject"].astype(str))
    if condition != "both":
        features = features[features["task"].str.upper() == condition.upper()]
    people = participants.query(query) if query else participants
    features = features[features["subject"].isin(people.index)]
    if features.empty:
        raise ValueError(f"No rows left for task={task!r}, condition={condition!r}")
    feature_names = [c for c in features.columns if c not in META_COLS]
    X = features[feature_names].to_numpy(dtype=float)
    groups = features["subject"].to_numpy()
    y = people.loc[groups, label_col].to_numpy(dtype=int)
    return X, y, groups, feature_names


@dataclass
class CVResult:
    subjects: np.ndarray
    y_true: np.ndarray
    proba: np.ndarray  # mean class-1 score per subject (0.5 = decision boundary)

    @property
    def balanced_accuracy(self) -> float:
        return float(balanced_accuracy_score(self.y_true, self.proba >= 0.5))

    @property
    def roc_auc(self) -> float:
        return float(roc_auc_score(self.y_true, self.proba))

    @property
    def chance_accuracy(self) -> float:
        """Plain accuracy of always guessing the largest class."""
        return float(max(np.mean(self.y_true), 1 - np.mean(self.y_true)))


def _aggregate(proba: np.ndarray, y: np.ndarray, groups: np.ndarray) -> CVResult:
    df = pd.DataFrame({"g": groups, "p": proba, "y": y}).groupby("g", sort=True)
    agg = df.agg(p=("p", "mean"), y=("y", "first"))
    return CVResult(agg.index.to_numpy(), agg["y"].to_numpy(), agg["p"].to_numpy())


def loso_cv(estimator, X, y, groups, param_grid: dict | None = None) -> CVResult:
    """Leave-one-subject-out CV. With ``param_grid``, tune on training folds only."""
    proba = np.zeros(len(y), dtype=float)
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        model = clone(estimator)
        if param_grid:
            inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
            model = GridSearchCV(
                model,
                param_grid,
                scoring="balanced_accuracy",
                cv=list(inner.split(X[train], y[train], groups[train])),
            )
        model.fit(X[train], y[train])
        proba[test] = _positive_score(model, X[test])
    return _aggregate(proba, y, groups)


def _positive_score(model, X) -> np.ndarray:
    """Score in (0, 1) for class 1, where 0.5 is the model's decision boundary.

    Models without ``predict_proba`` (the SVM) get a sigmoid of their decision
    value; Platt-scaled probabilities are unreliable with this few subjects.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-model.decision_function(X)))


def permutation_test(
    estimator, X, y, groups, n_permutations: int = 200, seed: int = SEED
) -> tuple[float, np.ndarray]:
    """p-value for balanced accuracy under shuffled subject labels.

    Labels are shuffled between subjects (every row of a subject keeps one
    label), and the full LOSO loop is rerun each time. No tuning is done here
    to keep the runtime reasonable.
    """
    rng = np.random.default_rng(seed)
    observed = loso_cv(estimator, X, y, groups).balanced_accuracy
    subjects, first_row = np.unique(groups, return_index=True)
    subject_labels = y[first_row]
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        shuffled = dict(zip(subjects, rng.permutation(subject_labels)))
        y_perm = np.array([shuffled[g] for g in groups])
        null[i] = loso_cv(estimator, X, y_perm, groups).balanced_accuracy
    p_value = (1 + np.sum(null >= observed)) / (1 + n_permutations)
    return float(p_value), null


def run_experiment(
    features: pd.DataFrame,
    participants: pd.DataFrame,
    task: str,
    models: list[str],
    condition: str = "both",
    pca: int | None = None,
    tune: bool = True,
    n_permutations: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run several models on one task. Returns (summary, per-subject predictions)."""
    X, y, groups, _ = build_dataset(features, participants, task, condition)
    summary, predictions = [], []
    for name in models:
        pipeline, grid = make_pipeline(name, pca=pca)
        result = loso_cv(pipeline, X, y, groups, grid if tune else None)
        row = {
            "task": task,
            "condition": condition,
            "model": name,
            "pca": pca or 0,
            "n_subjects": len(result.y_true),
            "n_positive": int(result.y_true.sum()),
            "balanced_accuracy": result.balanced_accuracy,
            "roc_auc": result.roc_auc,
            "majority_accuracy": result.chance_accuracy,
        }
        if n_permutations:
            row["p_value"], _ = permutation_test(pipeline, X, y, groups, n_permutations)
        summary.append(row)
        predictions.append(
            pd.DataFrame(
                {
                    "task": task,
                    "condition": condition,
                    "model": name,
                    "subject": result.subjects,
                    "y_true": result.y_true,
                    "proba": result.proba,
                }
            )
        )
    return pd.DataFrame(summary), pd.concat(predictions, ignore_index=True)

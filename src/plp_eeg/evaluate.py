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

from .config import CAP_SPLIT, META_COLS, SEED
from .features import feature_set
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
    average_subjects: bool = False,
    cap: str = "all",
    feature_sets: list[str] | None = None,
    max_rows_per_subject: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return X, y, groups (subject per row) and feature names for a task.

    ``feature_sets`` picks from band/asym/ratio/conn (default: all present).
    ``max_rows_per_subject`` randomly keeps at most that many rows per subject,
    which limits how much heavily recorded subjects weigh in training.

    ``cap`` ("all", "64" or "128") keeps only recordings from one cap type.
    Most 64-channel recordings come from the PLP group, so cap type is a
    possible shortcut for the classifier; "128" is the check for that.

    Subjects have between 1 and 14 recordings. With ``average_subjects`` each
    subject is reduced to one row (the mean of their recordings), so subjects
    with many recordings do not dominate training.
    """
    label_col, query = TASKS[task]
    features = features.assign(subject=features["subject"].astype(str))
    if condition != "both":
        features = features[features["task"].str.upper() == condition.upper()]
    if cap != "all":
        is_128 = features["n_channels_raw"] >= CAP_SPLIT
        features = features[is_128 if cap == "128" else ~is_128]
    people = participants.query(query) if query else participants
    features = features[features["subject"].isin(people.index)]
    if features.empty:
        raise ValueError(f"No rows left for task={task!r}, condition={condition!r}")
    feature_names = [c for c in features.columns if c not in META_COLS]
    if feature_sets:
        feature_names = [c for c in feature_names if feature_set(c) in feature_sets]
    # Columns that are empty for every row (e.g. connectivity in an epoch-level
    # table) cannot be imputed, so they are left out.
    feature_names = [c for c in feature_names if features[c].notna().any()]
    if not feature_names:
        raise ValueError(f"No features left for feature_sets={feature_sets!r}")
    if max_rows_per_subject:
        shuffled = features.sample(frac=1.0, random_state=SEED)
        features = shuffled.groupby("subject").head(max_rows_per_subject).sort_index()
    if average_subjects:
        features = features.groupby("subject", sort=True)[feature_names].mean().reset_index()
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
    estimator,
    X,
    y,
    groups,
    n_permutations: int = 200,
    param_grid: dict | None = None,
    observed: CVResult | None = None,
    seed: int = SEED,
    n_jobs: int = 1,
) -> dict:
    """Null distribution of the LOSO scores under shuffled subject labels.

    Labels are shuffled between subjects (every row of a subject keeps one
    label) and the whole procedure, tuning included when ``param_grid`` is
    given, is rerun each time. ``observed`` must come from that same procedure;
    it is computed here if not passed.

    The null matters beyond the p-value: pooled leave-one-subject-out scores
    are biased below 0.5 (taking a subject out shifts the training set away
    from their class), so on pure noise the AUC averages roughly 0.44-0.47
    for this design. Scores should be read against ``null_*_mean``, not 0.5.
    """
    from joblib import Parallel, delayed

    rng = np.random.default_rng(seed)
    if observed is None:
        observed = loso_cv(estimator, X, y, groups, param_grid)
    subjects, first_row = np.unique(groups, return_index=True)
    subject_labels = y[first_row]
    shuffles = []
    for _ in range(n_permutations):
        shuffled = dict(zip(subjects, rng.permutation(subject_labels)))
        shuffles.append(np.array([shuffled[g] for g in groups]))

    def one(y_perm: np.ndarray) -> tuple[float, float]:
        result = loso_cv(estimator, X, y_perm, groups, param_grid)
        return result.balanced_accuracy, result.roc_auc

    null = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(y_perm) for y_perm in shuffles))
    null_ba, null_auc = null[:, 0], null[:, 1]

    def p_value(null_scores: np.ndarray, score: float) -> float:
        return float((1 + np.sum(null_scores >= score)) / (1 + n_permutations))

    return {
        "p_value": p_value(null_ba, observed.balanced_accuracy),
        "p_value_auc": p_value(null_auc, observed.roc_auc),
        "null_ba_mean": float(null_ba.mean()),
        "null_ba_95": float(np.quantile(null_ba, 0.95)),
        "null_auc_mean": float(null_auc.mean()),
        "null_auc_95": float(np.quantile(null_auc, 0.95)),
        "null_ba": null_ba,
        "null_auc": null_auc,
    }


def feature_report(X: np.ndarray, y: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Per-feature group difference and model weights. Use one row per subject.

    cohen_d and the Mann-Whitney p/q values (q = Benjamini-Hochberg) describe
    each feature on its own; logreg_coef and rf_importance come from models fit
    on all subjects, so they describe the fit, not out-of-sample usefulness.
    """
    from scipy.stats import false_discovery_control, mannwhitneyu

    # A feature needs at least two values in each group; the rest are left out.
    n_pos = np.sum(~np.isnan(X[y == 1]), axis=0)
    n_neg = np.sum(~np.isnan(X[y == 0]), axis=0)
    usable = (n_pos >= 2) & (n_neg >= 2)
    X, names = X[:, usable], [n for n, ok in zip(names, usable) if ok]
    n_pos, n_neg = n_pos[usable], n_neg[usable]
    pos, neg = X[y == 1], X[y == 0]
    pooled = np.sqrt(
        ((n_pos - 1) * np.nanvar(pos, axis=0, ddof=1) + (n_neg - 1) * np.nanvar(neg, axis=0, ddof=1))
        / (n_pos + n_neg - 2)
    )
    cohen_d = (np.nanmean(pos, axis=0) - np.nanmean(neg, axis=0)) / pooled
    p_values = np.array(
        [mannwhitneyu(a[~np.isnan(a)], b[~np.isnan(b)]).pvalue for a, b in zip(pos.T, neg.T)]
    )
    logreg, _ = make_pipeline("logreg")
    forest, _ = make_pipeline("rf")
    report = pd.DataFrame(
        {
            "feature": names,
            "set": [feature_set(n) for n in names],
            "cohen_d": cohen_d,
            "p_value": p_values,
            "q_value": false_discovery_control(p_values),
            "logreg_coef": logreg.fit(X, y)["clf"].coef_[0],
            "rf_importance": forest.fit(X, y)["clf"].feature_importances_,
        }
    )
    return report.sort_values("p_value").reset_index(drop=True)


def run_experiment(
    features: pd.DataFrame,
    participants: pd.DataFrame,
    task: str,
    models: list[str],
    condition: str = "both",
    pca: int | None = None,
    tune: bool = True,
    n_permutations: int = 0,
    average_subjects: bool = False,
    cap: str = "all",
    feature_sets: list[str] | None = None,
    max_rows_per_subject: int | None = None,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run several models on one task. Returns (summary, per-subject predictions).

    With ``n_permutations`` the summary also gets p-values and the mean and
    95th percentile of the shuffled-label scores, from the same (tuned or
    untuned) procedure as the reported score.
    """
    X, y, groups, names = build_dataset(
        features, participants, task, condition, average_subjects, cap,
        feature_sets, max_rows_per_subject,
    )  # fmt: skip
    if average_subjects:
        rows = "subject"
    else:
        rows = "epoch" if "epoch" in features.columns else "recording"
    summary, predictions = [], []
    for name in models:
        pipeline, grid = make_pipeline(name, pca=pca)
        grid = grid if tune else None
        result = loso_cv(pipeline, X, y, groups, grid)
        row = {
            "task": task,
            "condition": condition,
            "model": name,
            "tuned": tune,
            "pca": pca or 0,
            "rows": rows,
            "cap": cap,
            "features": "+".join(feature_sets) if feature_sets else "all",
            "n_features": len(names),
            "n_subjects": len(result.y_true),
            "n_positive": int(result.y_true.sum()),
            "balanced_accuracy": result.balanced_accuracy,
            "roc_auc": result.roc_auc,
            "majority_accuracy": result.chance_accuracy,
        }
        if n_permutations:
            null = permutation_test(
                pipeline, X, y, groups, n_permutations, grid, observed=result, n_jobs=n_jobs
            )
            row["n_permutations"] = n_permutations
            row.update({k: v for k, v in null.items() if not isinstance(v, np.ndarray)})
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

"""Figures: model comparison, ROC curves, and region-level band power maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from .config import BANDS

_ROWS = ["frontal", "central", "posterior"]
_COLS = ["left", "mid", "right"]


def plot_model_comparison(summary: pd.DataFrame, out: Path) -> None:
    """Balanced accuracy and ROC AUC per model.

    0.5 is only the nominal chance level: leave-one-subject-out scores on
    shuffled labels average somewhat lower. When the summary has permutation
    results, the shuffled-label mean and 95th percentile are drawn per model.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    x = np.arange(len(summary))
    for ax, metric, null in zip(axes, ["balanced_accuracy", "roc_auc"], ["null_ba", "null_auc"]):
        ax.bar(x, summary[metric], color="#4477aa")
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="nominal chance")
        if f"{null}_mean" in summary:
            ax.hlines(summary[f"{null}_mean"], x - 0.4, x + 0.4, color="#ee6677",
                      label="shuffled labels: mean")  # fmt: skip
            ax.hlines(summary[f"{null}_95"], x - 0.4, x + 0.4, color="#ee6677",
                      linestyle=":", label="shuffled labels: 95th pct")  # fmt: skip
        ax.set_xticks(x, summary["model"])
        ax.set_ylim(0, 1)
        ax.set_title(metric.replace("_", " "))
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{summary['task'].iloc[0]} ({summary['condition'].iloc[0]})")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_roc(predictions: pd.DataFrame, out: Path) -> None:
    """One subject-level ROC curve per model."""
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for model, df in predictions.groupby("model"):
        fpr, tpr, _ = roc_curve(df["y_true"], df["proba"])
        ax.plot(fpr, tpr, label=model)
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_feature_comparison(summary: pd.DataFrame, out: Path) -> None:
    """Heatmaps of balanced accuracy and ROC AUC: feature set (+PCA) by model."""
    summary = summary.assign(
        variant=summary["features"]
        + summary["pca"].map(lambda k: f" (PCA {k})" if k else "")
        + summary["n_features"].map(lambda n: f" [{n}]")
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * summary["variant"].nunique() + 1.8))
    for ax, metric in zip(axes, ["balanced_accuracy", "roc_auc"]):
        table = summary.pivot(index="variant", columns="model", values=metric)
        table = table.loc[summary["variant"].unique(), summary["model"].unique()]
        im = ax.imshow(table.to_numpy(), cmap="RdBu_r", vmin=0.2, vmax=0.8, aspect="auto")
        ax.set_xticks(range(table.shape[1]), table.columns)
        ax.set_yticks(range(table.shape[0]), table.index if ax is axes[0] else [])
        for (i, j), value in np.ndenumerate(table.to_numpy()):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"{metric.replace('_', ' ')} (nominal chance 0.50)")
    fig.colorbar(im, ax=axes, shrink=0.8)
    fig.suptitle(f"{summary['task'].iloc[0]}: feature sets [number of features]")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_report(report: pd.DataFrame, out: Path, title: str, top: int = 15) -> None:
    """Effect size of the features with the smallest p-values, with q-values."""
    best = report.nsmallest(top, "p_value").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(best) + 1.5))
    ax.barh(best["feature"], best["cohen_d"], color="#4477aa")
    for y_pos, (d, q) in enumerate(zip(best["cohen_d"], best["q_value"])):
        ax.text(d, y_pos, f" q={q:.2f} ", va="center", ha="left" if d >= 0 else "right", fontsize=7)
    ax.axvline(0, color="black", linewidth=1)
    ax.margins(x=0.25)
    ax.set_xlabel("Cohen's d (positive class minus negative class)")
    n_sig = int((report["q_value"] < 0.05).sum())
    ax.set_title(f"{title}: top {len(best)} of {len(report)} features; {n_sig} with q < 0.05")
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_region_maps(
    features: pd.DataFrame, participants: pd.DataFrame, out: Path
) -> None:
    """Mean log relative band power on the 3x3 scalp grid, per group.

    Rows are groups, columns are bands; each panel is nose-up (frontal on top).
    """
    groups = {
        "PLP": participants.query("Pain == 1").index,
        "Amputee, no PLP": participants.query("Amputee == 1 and Pain == 0").index,
        "Control": participants.query("Amputee == 0").index,
    }
    per_subject = features.assign(subject=features["subject"].astype(str))
    per_subject = per_subject.groupby("subject").mean(numeric_only=True)
    fig, axes = plt.subplots(
        len(groups),
        len(BANDS),
        figsize=(3.0 * len(BANDS), 2.4 * len(groups)),
        squeeze=False,
        layout="constrained",
    )
    for j, band in enumerate(BANDS):
        cols = [f"{r}_{c}_{band}" for r in _ROWS for c in _COLS]
        grids, sizes = [], []
        for subjects in groups.values():
            rows = per_subject.loc[per_subject.index.intersection(subjects)]
            sizes.append(len(rows))
            grids.append(
                np.array(
                    [rows[c].mean() if c in rows.columns else np.nan for c in cols]
                ).reshape(3, 3)
            )
        # One colour scale per band, shared by the three groups.
        vmin, vmax = np.nanmin(grids), np.nanmax(grids)
        for i, (label, grid) in enumerate(zip(groups, grids)):
            ax = axes[i, j]
            im = ax.imshow(grid, cmap="viridis", vmin=vmin, vmax=vmax)
            ax.set_xticks(range(3), _COLS, fontsize=7)
            ax.set_yticks(range(3), _ROWS, fontsize=7)
            if i == 0:
                ax.set_title(band)
            if j == 0:
                ax.set_ylabel(f"{label}\n(n={sizes[i]})", fontsize=8)
        fig.colorbar(im, ax=axes[:, j], shrink=0.6, label="log10 rel. power")
    fig.savefig(out, dpi=150)
    plt.close(fig)

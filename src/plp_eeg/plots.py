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
    """Balanced accuracy and ROC AUC per model, with the 0.5 chance line."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for ax, metric in zip(axes, ["balanced_accuracy", "roc_auc"]):
        ax.bar(summary["model"], summary[metric], color="#4477aa")
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="chance")
        ax.set_ylim(0, 1)
        ax.set_title(metric.replace("_", " "))
    axes[0].legend(frameon=False)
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

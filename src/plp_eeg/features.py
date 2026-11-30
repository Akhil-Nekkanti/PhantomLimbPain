"""Spectral features: relative band power and peak alpha frequency per region.

Everything here works on plain NumPy arrays so it can be tested without MNE.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import welch

from .config import BANDS, PAF_RANGE


def compute_psd(data: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD of ``data`` shaped (n_epochs, n_channels, n_times)."""
    nperseg = min(data.shape[-1], int(round(sfreq * 2)))
    freqs, psd = welch(data, fs=sfreq, nperseg=nperseg, axis=-1)
    return freqs, psd


def region_psd(psd: np.ndarray, regions: list[str | None]) -> dict[str, np.ndarray]:
    """Average the PSD over the channels of each region -> {region: (n_epochs, n_freqs)}."""
    labels = np.array([r if r is not None else "" for r in regions])
    return {
        region: psd[:, labels == region, :].mean(axis=1)
        for region in sorted(set(labels) - {""})
    }


def spectral_features(psd: np.ndarray, freqs: np.ndarray) -> dict[str, np.ndarray]:
    """Features from a PSD shaped (..., n_freqs).

    Band power is relative (share of 1-30 Hz power) and log10-scaled, which
    removes overall amplitude differences between caps and subjects.
    """
    lo = min(b[0] for b in BANDS.values())
    hi = max(b[1] for b in BANDS.values())
    total = psd[..., (freqs >= lo) & (freqs < hi)].sum(axis=-1)
    out = {}
    for band, (f_lo, f_hi) in BANDS.items():
        power = psd[..., (freqs >= f_lo) & (freqs < f_hi)].sum(axis=-1)
        out[band] = np.log10(power / total)
    alpha = (freqs >= PAF_RANGE[0]) & (freqs <= PAF_RANGE[1])
    out["paf"] = (psd[..., alpha] * freqs[alpha]).sum(axis=-1) / psd[..., alpha].sum(axis=-1)
    return out


def extract_features(
    data: np.ndarray,
    sfreq: float,
    regions: list[str | None],
    level: str = "recording",
) -> pd.DataFrame:
    """Feature table for one recording.

    level="recording": one row (PSD averaged over epochs first).
    level="epoch": one row per epoch, with an ``epoch`` column.
    """
    if level not in ("recording", "epoch"):
        raise ValueError(f"level must be 'recording' or 'epoch', got {level!r}")
    freqs, psd = compute_psd(data, sfreq)
    if level == "recording":
        psd = psd.mean(axis=0, keepdims=True)
    columns = {}
    for region, reg_psd in region_psd(psd, regions).items():
        for name, values in spectral_features(reg_psd, freqs).items():
            columns[f"{region}_{name}"] = values
    df = pd.DataFrame(columns)
    if level == "epoch":
        df.insert(0, "epoch", np.arange(len(df)))
    return df

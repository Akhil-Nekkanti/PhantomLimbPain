"""Spectral features per scalp region, in four sets.

band   log relative power in delta/theta/alpha/beta, plus peak alpha frequency
asym   right-minus-left difference of the band powers (frontal, central, posterior)
ratio  theta/alpha and theta/beta power ratios (log)
conn   imaginary coherence between pairs of regions in theta, alpha and beta

Everything here works on plain NumPy arrays so it can be tested without MNE.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.signal import welch

from .config import BANDS, PAF_RANGE, SEED

ROWS = ("frontal", "central", "posterior")
SIDES = ("left", "mid", "right")
REGIONS = tuple(f"{row}_{side}" for row in ROWS for side in SIDES)
CONN_BANDS = ("theta", "alpha", "beta")
CONN_EPOCHS = 40  # every connectivity estimate uses exactly this many epochs
CONN_DRAWS = 10  # random draws of CONN_EPOCHS epochs that are averaged
# Region centres as fractions of the head radius (regions are cut at +/-0.3).
_CENTRE_X = {"left": -0.6, "mid": 0.0, "right": 0.6}
_CENTRE_Y = {"frontal": 0.6, "central": 0.0, "posterior": -0.6}
FEATURE_SETS = ("band", "asym", "ratio", "conn")


def feature_set(column: str) -> str:
    """Which feature set a feature-table column belongs to."""
    for prefix, name in (("asym_", "asym"), ("ratio_", "ratio"), ("icoh_", "conn")):
        if column.startswith(prefix):
            return name
    return "band"


def compute_psd(data: np.ndarray, sfreq: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD of ``data`` shaped (n_epochs, n_channels, n_times)."""
    nperseg = min(data.shape[-1], int(round(sfreq * 2)))
    freqs, psd = welch(data, fs=sfreq, nperseg=nperseg, axis=-1)
    return freqs, psd


def _region_masks(regions: list[str | None]) -> dict[str, np.ndarray]:
    labels = np.array([r if r is not None else "" for r in regions])
    return {region: labels == region for region in REGIONS if (labels == region).any()}


def region_psd(psd: np.ndarray, regions: list[str | None]) -> dict[str, np.ndarray]:
    """Average the PSD over the channels of each region -> {region: (n_epochs, n_freqs)}."""
    return {r: psd[:, mask, :].mean(axis=1) for r, mask in _region_masks(regions).items()}


def spectral_features(psd: np.ndarray, freqs: np.ndarray) -> dict[str, np.ndarray]:
    """Band features from a PSD shaped (..., n_freqs).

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


def representative_channels(
    regions: list[str | None], positions: np.ndarray | None = None
) -> dict[str, int]:
    """One channel index per region: the channel nearest the region's centre.

    Without positions the first channel of each region is used.
    """
    masks = _region_masks(regions)
    if positions is None:
        return {region: int(np.flatnonzero(mask)[0]) for region, mask in masks.items()}
    xy = np.asarray(positions, dtype=float)[:, :2]
    radius = np.nanmax(np.linalg.norm(xy, axis=1)) or 1.0
    reps = {}
    for region, mask in masks.items():
        row, side = region.split("_")
        centre = np.array([_CENTRE_X[side], _CENTRE_Y[row]]) * radius
        distance = np.where(mask, np.linalg.norm(xy - centre, axis=1), np.inf)
        if np.isfinite(distance).any():
            reps[region] = int(np.nanargmin(distance))
    return reps


def connectivity_features(
    data: np.ndarray,
    sfreq: float,
    regions: list[str | None],
    positions: np.ndarray | None = None,
) -> dict[str, float]:
    """Absolute imaginary coherence between regions, one value per recording.

    The imaginary part ignores zero-lag coupling, which on the scalp is mostly
    volume conduction. Two choices keep the estimate from encoding how much
    data a recording has, which differs between the groups in this dataset:

    * one channel per region (nearest its centre) instead of the region mean,
      because averaging more channels (128-cap) raises coherence by itself;
    * always exactly ``CONN_EPOCHS`` epochs, averaged over ``CONN_DRAWS``
      random draws, because the estimate's bias grows as epochs get fewer.
      Recordings with fewer epochs than that get NaN.

    The imaginary coherency is averaged over the band before taking the
    absolute value, so noise in single frequency bins partly cancels.
    """
    names = {
        (band, a, b): f"icoh_{band}_{a}__{b}"
        for a, b in combinations(REGIONS, 2)
        for band in CONN_BANDS
    }
    out = dict.fromkeys(names.values(), np.nan)
    reps = representative_channels(regions, positions)
    if len(data) < CONN_EPOCHS or len(reps) < 2:
        return out
    present = list(reps)
    signals = data[:, [reps[r] for r in present], :]
    spectra = np.fft.rfft(signals * np.hanning(signals.shape[-1]), axis=-1)
    freqs = np.fft.rfftfreq(signals.shape[-1], d=1.0 / sfreq)
    band_masks = {b: (freqs >= BANDS[b][0]) & (freqs < BANDS[b][1]) for b in CONN_BANDS}
    rng = np.random.default_rng(SEED)
    total = {band: np.zeros((len(present), len(present))) for band in CONN_BANDS}
    for _ in range(CONN_DRAWS):
        s = spectra[rng.choice(len(spectra), CONN_EPOCHS, replace=False)]
        power = (np.abs(s) ** 2).mean(axis=0)  # (n_regions, n_freqs)
        cross = np.einsum("eif,ejf->ijf", s, np.conj(s)) / CONN_EPOCHS
        imag_coh = np.imag(cross / np.sqrt(power[:, None, :] * power[None, :, :]))
        for band, mask in band_masks.items():
            total[band] += np.abs(imag_coh[:, :, mask].mean(axis=-1))
    for (band, a, b), name in names.items():
        if a in reps and b in reps:
            out[name] = float(total[band][present.index(a), present.index(b)] / CONN_DRAWS)
    return out


def extract_features(
    data: np.ndarray,
    sfreq: float,
    regions: list[str | None],
    level: str = "recording",
    positions: np.ndarray | None = None,
) -> pd.DataFrame:
    """Feature table for one recording.

    level="recording": one row (PSD averaged over epochs first), all four sets.
    level="epoch": one row per epoch with an ``epoch`` column; no ``conn``
    features, since coherence needs averaging over epochs.
    A region with no clean channel gives NaN features.
    """
    if level not in ("recording", "epoch"):
        raise ValueError(f"level must be 'recording' or 'epoch', got {level!r}")
    freqs, psd = compute_psd(data, sfreq)
    if level == "recording":
        psd = psd.mean(axis=0, keepdims=True)
    n_rows = psd.shape[0]
    missing = np.full(n_rows, np.nan)
    by_region = {r: spectral_features(p, freqs) for r, p in region_psd(psd, regions).items()}

    def value(region: str, name: str) -> np.ndarray:
        return by_region[region][name] if region in by_region else missing

    columns: dict[str, np.ndarray] = {}
    for region in REGIONS:
        for name in (*BANDS, "paf"):
            columns[f"{region}_{name}"] = value(region, name)
    for row in ROWS:
        for band in BANDS:
            columns[f"asym_{row}_{band}"] = value(f"{row}_right", band) - value(f"{row}_left", band)
    for region in REGIONS:
        columns[f"ratio_{region}_theta_alpha"] = value(region, "theta") - value(region, "alpha")
        columns[f"ratio_{region}_theta_beta"] = value(region, "theta") - value(region, "beta")
    if level == "recording":
        columns.update(connectivity_features(data, sfreq, regions, positions))
    df = pd.DataFrame(columns, index=range(n_rows))
    if level == "epoch":
        df.insert(0, "epoch", np.arange(n_rows))
    return df

"""Shared constants and settings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DATASET_ID = "ds006921"
DATASET_TAG = "1.1.1"

DATA_DIR = Path("data")
BIDS_ROOT = DATA_DIR / DATASET_ID
EPOCHS_DIR = DATA_DIR / "derivatives" / "epochs"  # cleaned epochs, one .npz per recording
FEATURES_PATH =DATA_DIR / "derivatives" / "features.csv"
RESULTS_DIR = Path("results")

# Frequency bands in Hz, [low, high).
BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
# Window used for the peak alpha frequency (centre of gravity).
PAF_RANGE = (7.0, 13.0)

# Columns of the feature table that are not features.
META_COLS = [
    "subject", "session", "task", "run", "epoch",
    "n_channels_raw", "n_channels", "n_epochs",
]  # fmt: skip

# Recordings come from a 64-channel cap (63 EEG channels) or a 128-channel cap
# (122). Anything below this many raw EEG channels counts as the 64 cap.
CAP_SPLIT = 100

# Recordings with fewer clean epochs than this (40 s of data) are left out of
# the feature table: their spectra are too noisy to describe the subject.
MIN_EPOCHS = 20

SEED = 0


@dataclass(frozen=True)
class PreprocConfig:
    """Preprocessing settings. The raw data is 2400 Hz with 50 Hz line noise."""

    l_freq: float = 1.0
    h_freq: float = 45.0  # below 50 Hz, so no separate notch filter is needed
    sfreq: float = 250.0
    epoch_sec: float = 2.0
    reject_uv: float | None = 150.0  # drop epochs whose peak-to-peak exceeds this
    noisy_ratio: float = 3.0  # drop channels this many times noisier than the median
    max_bad_epoch_frac: float = 0.3  # drop channels over reject_uv in more epochs than this
    widespread_frac: float = 0.2  # an epoch with more channels over than this is a whole-head artifact
    min_channel_frac: float = 0.5 # skip a recording that keeps fewer channels than this
    ica: bool = True
    ica_components: int = 20

"""Raw EEG -> clean 2-second epochs, plus a scalp region for every channel."""

from __future__ import annotations

import logging

import mne
import numpy as np

from .config import SEED, PreprocConfig

log = logging.getLogger(__name__)

_FRONTAL_EOG_PROXIES = ("Fp1", "Fp2", "AF7", "AF8", "Fpz")


def channel_regions(info: mne.Info) -> list[str | None]:
    """Assign each channel to one cell of a 3x3 scalp grid using its position.

    The dataset mixes 64- and 128-channel caps, so features are defined on
    regions (frontal/central/posterior x left/mid/right) rather than channels.
    Channels without a position get ``None`` and are left out of the features.
    """
    montage = info.get_montage()
    if montage is None:
        montage = mne.channels.make_standard_montage("standard_1005")
    ch_pos = montage.get_positions()["ch_pos"]
    known = {
        name: np.asarray(ch_pos[name], dtype=float)
        for name in info["ch_names"]
        if name in ch_pos and np.all(np.isfinite(ch_pos[name]))
    }
    if not known:
        return [None] * len(info["ch_names"])
    # Head frame: +x right, +y front. Scale by the cap's own radius.
    radius = max(np.linalg.norm(p[:2]) for p in known.values()) or 1.0
    cut = 0.3 * radius
    regions: list[str | None] = []
    for name in info["ch_names"]:
        if name not in known:
            regions.append(None)
            continue
        x, y = known[name][:2]
        ap = "frontal" if y > cut else "posterior" if y < -cut else "central"
        lr = "left" if x < -cut else "right" if x > cut else "mid"
        regions.append(f"{ap}_{lr}")
    return regions


def _run_ica(raw: mne.io.BaseRaw, cfg: PreprocConfig) -> None:
    """Remove eye and muscle components in place."""
    n_comp = min(cfg.ica_components, len(raw.ch_names) - 1)
    ica = mne.preprocessing.ICA(n_components=n_comp, rng=SEED, max_iter=500)
    ica.fit(raw, picks="eeg", verbose="ERROR")
    bad: set[int] = set()
    # Prefer real EOG channels (128-channel sessions have them); otherwise use
    # frontal EEG channels as a stand-in. Names are upper case in this dataset.
    eog_chs = [raw.ch_names[i] for i in mne.pick_types(raw.info, eog=True)]
    if not eog_chs:
        wanted = {name.upper() for name in _FRONTAL_EOG_PROXIES}
        eog_chs = [ch for ch in raw.ch_names if ch.upper() in wanted]
    if eog_chs:
        eog_idx, _ = ica.find_bads_eog(raw, ch_name=eog_chs, verbose="ERROR")
        bad.update(eog_idx)
    try:
        muscle_idx, _ = ica.find_bads_muscle(raw, verbose="ERROR")
        bad.update(muscle_idx)
    except Exception as err:  # needs channel positions; skip if unavailable
        log.warning("Muscle component detection skipped: %s", err)
    ica.exclude = sorted(int(i) for i in bad)
    log.info("  ICA: removing %d of %d components", len(ica.exclude), n_comp)
    ica.apply(raw, verbose="ERROR")


def preprocess_raw(raw: mne.io.BaseRaw, cfg: PreprocConfig = PreprocConfig()) -> mne.Epochs:
    """Filter, resample, re-reference, optionally run ICA, and cut into epochs."""
    raw = raw.copy().load_data(verbose="ERROR")
    raw.pick(["eeg", "eog"])  # EOG is kept only to help ICA find eye components
    raw.filter(cfg.l_freq, cfg.h_freq, picks=["eeg", "eog"], verbose="ERROR")
    if raw.info["sfreq"] > cfg.sfreq:
        raw.resample(cfg.sfreq, verbose="ERROR")
    raw.set_eeg_reference("average", verbose="ERROR")
    if cfg.ica:
        _run_ica(raw, cfg)
    raw.pick("eeg")
    epochs = mne.make_fixed_length_epochs(
        raw, duration=cfg.epoch_sec, preload=True, verbose="ERROR"
    )
    if cfg.reject_uv:
        epochs.drop_bad(reject={"eeg": cfg.reject_uv * 1e-6}, verbose="ERROR")
    return epochs

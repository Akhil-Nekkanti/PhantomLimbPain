"""Raw EEG -> clean 2-second epochs, plus a scalp region for every channel."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path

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


def cache_path(out_dir: Path, rec: dict) -> Path:
    name = f"sub-{rec['subject']}_ses-{rec['session']}_task-{rec['task']}_run-{rec['run']}"
    return out_dir / f"{name}.npz"


def config_key(cfg: PreprocConfig) -> str:
    """Text form of the preprocessing settings, stored with every cached file."""
    return json.dumps(asdict(cfg), sort_keys=True)


def cached_with(path: Path, cfg: PreprocConfig) -> bool:
    """True if ``path`` exists and was produced with exactly these settings."""
    if not path.exists():
        return False
    with np.load(path) as npz:
        return "config" in npz and str(npz["config"]) == config_key(cfg)


def save_epochs(
    path: Path, epochs: mne.Epochs, n_channels_raw: int, cfg: PreprocConfig = PreprocConfig()
) -> None:
    """Cache cleaned epochs so features can be recomputed without the raw data.

    Stored: data in volts as float32 (n_epochs, n_channels, n_times), sampling
    rate, channel names, head-frame positions, scalp region per channel, the
    channel count before cleaning, and the preprocessing settings used.
    """
    montage = epochs.get_montage()
    ch_pos = montage.get_positions()["ch_pos"] if montage is not None else {}
    positions = np.array(
        [ch_pos.get(name, (np.nan, np.nan, np.nan)) for name in epochs.ch_names], dtype=float
    )
    regions = [r or "" for r in channel_regions(epochs.info)]
    np.savez(
        path,
        data=epochs.get_data(copy=False).astype(np.float32),
        sfreq=float(epochs.info["sfreq"]),
        ch_names=np.array(epochs.ch_names),
        positions=positions,
        regions=np.array(regions),
        n_channels_raw=int(n_channels_raw),
        config=config_key(cfg),
    )


def load_epochs(path: Path) -> dict:
    """Read a cached recording; subject/session/task/run come from the file name."""
    entities = dict(part.split("-", 1) for part in path.stem.split("_"))
    with np.load(path) as npz:
        return {
            "subject": entities["sub"],
            "session": entities["ses"],
            "task": entities["task"],
            "run": entities["run"],
            "data": npz["data"].astype(float),
            "sfreq": float(npz["sfreq"]),
            "ch_names": [str(n) for n in npz["ch_names"]],
            "positions": npz["positions"],
            "regions": [str(r) or None for r in npz["regions"]],
            "n_channels_raw": int(npz["n_channels_raw"]),
        }


def find_noisy_channels(data: np.ndarray, ratio: float = 3.0) -> np.ndarray:
    """Boolean mask of channels that are flat or far noisier than the rest.

    ``data`` is (n_channels, n_times). A channel is bad if its robust standard
    deviation is more than ``ratio`` times the median channel's, or under a
    thousandth of it (dead or stuck: after filtering such a channel is tiny
    but not exactly zero, and the average reference would turn it into a copy
    of the negated reference). The low bound is deliberately loose because
    channels near the recording reference are legitimately small.
    On the real data one or two noisy channels (often TP9/TP10 or FP1) were
    enough to push every epoch over the rejection threshold.
    """
    centred = data - np.median(data, axis=1, keepdims=True)
    sd = 1.4826 * np.median(np.abs(centred), axis=1)
    typical = np.median(sd)
    return (sd > ratio * typical) | (sd <= 1e-3 * typical)


def _drop_channels(inst, mask: np.ndarray, eeg_names: list[str], why: str) -> None:
    bad = [name for name, is_bad in zip(eeg_names, mask) if is_bad]
    if bad:
        log.info("  dropping %d %s channel(s): %s", len(bad), why, ", ".join(bad))
        inst.drop_channels(bad)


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
    if raw.info["bads"]:  # channels the dataset authors flagged in channels.tsv
        raw.drop_channels(raw.info["bads"])
    raw.pick(["eeg", "eog"])  # EOG is kept only to help ICA find eye components
    raw.filter(cfg.l_freq, cfg.h_freq, picks=["eeg", "eog"], verbose="ERROR")
    if raw.info["sfreq"] > cfg.sfreq:
        raw.resample(cfg.sfreq, verbose="ERROR")
    # Noisy channels go before the average reference, which they would pollute.
    eeg_names = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
    noisy = find_noisy_channels(raw.get_data(picks=eeg_names), cfg.noisy_ratio)
    _drop_channels(raw, noisy, eeg_names, "noisy")
    raw.set_eeg_reference("average", verbose="ERROR")
    if cfg.ica:
        _run_ica(raw, cfg)
    raw.pick("eeg")
    epochs = mne.make_fixed_length_epochs(
        raw, duration=cfg.epoch_sec, preload=True, verbose="ERROR"
    )
    if cfg.reject_uv:
        threshold = cfg.reject_uv * 1e-6
        # A channel that breaks the threshold in many epochs is dropped instead
        # of letting it reject those epochs. Epochs where many channels are over
        # at once (movement, blinks) are a whole-head artifact, not a channel
        # fault, so they are left out of this count and removed as epochs below.
        bad = np.ptp(epochs.get_data(copy=False), axis=-1) > threshold
        local = bad[bad.mean(axis=1) <= cfg.widespread_frac]
        over = local.mean(axis=0) if len(local) else np.zeros(bad.shape[1])
        if (over > cfg.max_bad_epoch_frac).any():
            _drop_channels(
                epochs, over > cfg.max_bad_epoch_frac, list(epochs.ch_names), "artifact-heavy"
            )
            epochs.set_eeg_reference("average", verbose="ERROR")
        epochs.drop_bad(reject={"eeg": threshold}, verbose="ERROR")
    return epochs

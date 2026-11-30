"""Tests on synthetic data (no dataset download needed)."""

import numpy as np
import pandas as pd
import pytest

from plp_eeg.evaluate import build_dataset, loso_cv, permutation_test, run_experiment
from plp_eeg.features import extract_features
from plp_eeg.models import make_pipeline

SFREQ = 250.0


def _sine_epochs(freq, n_epochs=5, n_channels=4, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(SFREQ * 2)) / SFREQ
    signal = np.sin(2 * np.pi * freq * t)
    return signal + 0.05 * rng.standard_normal((n_epochs, n_channels, t.size))


def test_band_power_and_peak_alpha_follow_the_signal():
    regions = ["frontal_mid", "frontal_mid", "posterior_mid", None]
    feats = extract_features(_sine_epochs(10.0), SFREQ, regions).iloc[0]
    assert feats["frontal_mid_alpha"] > feats["frontal_mid_theta"]
    assert feats["frontal_mid_alpha"] > feats["frontal_mid_beta"]
    assert feats["posterior_mid_paf"] == pytest.approx(10.0, abs=0.3)
    theta = extract_features(_sine_epochs(6.0), SFREQ, regions).iloc[0]
    assert theta["frontal_mid_theta"] > theta["frontal_mid_alpha"]


def test_feature_levels():
    regions = ["central_left"] * 4
    data = _sine_epochs(10.0, n_epochs=7)
    assert len(extract_features(data, SFREQ, regions, level="recording")) == 1
    per_epoch = extract_features(data, SFREQ, regions, level="epoch")
    assert len(per_epoch) == 7 and list(per_epoch["epoch"]) == list(range(7))


def _toy_tables(signal: float, n_subjects=20, n_recordings=4, seed=0):
    """Feature table where feature f0 separates the Pain groups by ``signal``."""
    rng = np.random.default_rng(seed)
    subjects = [str(i) for i in range(1, n_subjects + 1)]
    pain = np.array([1] * (n_subjects // 2) + [0] * (n_subjects - n_subjects // 2))
    participants = pd.DataFrame(
        {"Pain": pain, "Amputee": np.ones(n_subjects, dtype=int)}, index=subjects
    )
    rows = []
    for subject, label in zip(subjects, pain):
        for run in range(n_recordings):
            x = rng.standard_normal(5)
            x[0] += signal * label
            rows.append(
                {"subject": subject, "session": "1", "run": run + 1,
                 "task": "EYESCLOSED" if run % 2 == 0 else "EYESOPEN",
                 **{f"f{k}": v for k, v in enumerate(x)}}
            )
    return pd.DataFrame(rows), participants


def test_loso_keeps_subjects_together_and_finds_signal():
    features, participants = _toy_tables(signal=4.0)
    X, y, groups, names = build_dataset(features, participants, "plp_vs_noplp")
    assert names == [f"f{k}" for k in range(5)]
    pipeline, grid = make_pipeline("logreg")
    result = loso_cv(pipeline, X, y, groups, grid)
    assert len(result.y_true) == 20  # one prediction per subject, not per row
    assert result.balanced_accuracy > 0.9 and result.roc_auc > 0.9


def test_condition_filter():
    features, participants = _toy_tables(signal=0.0)
    X, *_ = build_dataset(features, participants, "plp_vs_noplp", condition="EYESOPEN")
    assert len(X) == 40


def test_permutation_test_separates_signal_from_noise():
    pipeline, _ = make_pipeline("logreg")
    X, y, groups, _ = build_dataset(*_toy_tables(signal=4.0), "plp_vs_noplp")
    p_signal, null = permutation_test(pipeline, X, y, groups, n_permutations=30)
    assert p_signal < 0.05 and len(null) == 30
    X, y, groups, _ = build_dataset(*_toy_tables(signal=0.0), "plp_vs_noplp")
    p_noise, _ = permutation_test(pipeline, X, y, groups, n_permutations=30)
    assert p_noise > 0.05


def test_run_experiment_outputs():
    features, participants = _toy_tables(signal=4.0)
    summary, predictions = run_experiment(
        features, participants, "plp_vs_noplp", ["logreg", "knn", "rf"], pca=3, tune=False
    )
    assert list(summary["model"]) == ["logreg", "knn", "rf"]
    assert len(predictions) == 3 * 20
    assert (summary["balanced_accuracy"] > 0.8).all()


def test_preprocessing_on_synthetic_raw():
    mne = pytest.importorskip("mne")
    from plp_eeg.config import PreprocConfig
    from plp_eeg.preprocess import channel_regions, preprocess_raw

    names = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
    rng = np.random.default_rng(0)
    data = 10e-6 * rng.standard_normal((len(names), int(1000 * 20)))
    raw = mne.io.RawArray(data, mne.create_info(names, 1000.0, "eeg"), verbose="ERROR")
    raw.set_montage("standard_1020")

    for ica in (False, True):
        epochs = preprocess_raw(raw, PreprocConfig(ica=ica, ica_components=5))
        assert epochs.info["sfreq"] == 250.0
        assert len(epochs) == 10 and epochs.get_data().shape[-1] == 500

    regions = dict(zip(names, channel_regions(epochs.info)))
    assert regions["Fz"] == "frontal_mid"
    assert regions["C3"] == "central_left"
    assert regions["O2"].startswith("posterior")
    table = extract_features(epochs.get_data(), 250.0, list(regions.values()))
    assert table.shape[0] == 1 and not table.isna().any().any()

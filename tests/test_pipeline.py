"""Tests on synthetic data (no dataset download needed)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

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


def test_feature_sets_asymmetry_and_connectivity():
    from plp_eeg.features import FEATURE_SETS, feature_set

    rng = np.random.default_rng(1)
    t = np.arange(int(SFREQ * 2)) / SFREQ
    n_epochs = 40
    phase = rng.uniform(0, 2 * np.pi, (n_epochs, 1))
    alpha = np.sin(2 * np.pi * 10 * t + phase)
    lagged = np.sin(2 * np.pi * 10 * t + phase - np.pi / 2)  # constant 90 degree lag
    noise = lambda: 0.5 * rng.standard_normal((n_epochs, t.size))  # noqa: E731
    data = np.stack(
        [3 * alpha + noise(), alpha + noise(), lagged + noise(), noise()], axis=1
    )
    regions = ["frontal_right", "frontal_left", "posterior_left", "posterior_right"]
    feats = extract_features(data, SFREQ, regions).iloc[0]

    assert {feature_set(c) for c in feats.index} == set(FEATURE_SETS)
    # Right frontal has more relative alpha than left frontal.
    assert feats["asym_frontal_alpha"] > 0
    assert feats["ratio_frontal_right_theta_alpha"] < 0
    # Lagged alpha coupling shows up; the zero-lag pair and pure noise do not.
    coupled = feats["icoh_alpha_frontal_left__posterior_left"]
    # (The value is a band average, so off-peak noise bins pull it below 1.)
    assert coupled > 0.3
    assert coupled > 1.5 * feats["icoh_alpha_frontal_left__frontal_right"]
    assert coupled > 1.5 * feats["icoh_alpha_frontal_left__posterior_right"]
    # Regions without channels give NaN, and epoch level has no connectivity.
    assert np.isnan(feats["central_mid_alpha"])
    per_epoch = extract_features(data, SFREQ, regions, level="epoch")
    assert not any(c.startswith("icoh_") for c in per_epoch.columns)


def test_feature_set_selection_and_row_cap():
    features, participants = _toy_tables(signal=4.0)
    features["asym_frontal_alpha"] = 0.0
    features["icoh_alpha_a__b"] = np.nan  # empty column must be dropped
    _, _, _, names = build_dataset(features, participants, "plp_vs_noplp", feature_sets=["asym"])
    assert names == ["asym_frontal_alpha"]
    X, _, groups, names = build_dataset(
        features, participants, "plp_vs_noplp", max_rows_per_subject=2
    )
    assert len(X) == 40 and "icoh_alpha_a__b" not in names
    assert pd.Series(groups).value_counts().eq(2).all()


def test_feature_report_ranks_the_real_feature_first():
    from plp_eeg.evaluate import feature_report

    X, y, _, names = build_dataset(
        *_toy_tables(signal=4.0), "plp_vs_noplp", average_subjects=True
    )
    report = feature_report(X, y, names)
    assert report.iloc[0]["feature"] == "f0" and report.iloc[0]["cohen_d"] > 2
    assert report.iloc[0]["q_value"] < 0.05 and (report["q_value"].iloc[1:] > 0.05).all()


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


def test_average_subjects_gives_one_row_per_subject():
    features, participants = _toy_tables(signal=4.0)
    X, y, groups, _ = build_dataset(
        features, participants, "plp_vs_noplp", average_subjects=True
    )
    assert len(X) == 20 and len(set(groups)) == 20
    assert y.sum() == 10
    subject_1 = features[features["subject"] == "1"]["f0"].mean()
    assert X[list(groups).index("1"), 0] == pytest.approx(subject_1)


def test_permutation_test_separates_signal_from_noise():
    pipeline, _ = make_pipeline("logreg")
    X, y, groups, _ = build_dataset(*_toy_tables(signal=4.0), "plp_vs_noplp")
    signal = permutation_test(pipeline, X, y, groups, n_permutations=30)
    assert signal["p_value"] < 0.05 and signal["p_value_auc"] < 0.05
    assert len(signal["null_ba"]) == 30 and 0.2 < signal["null_auc_mean"] < 0.7
    X, y, groups, _ = build_dataset(*_toy_tables(signal=0.0), "plp_vs_noplp")
    noise = permutation_test(pipeline, X, y, groups, n_permutations=30)
    assert noise["p_value"] > 0.05


def test_permutation_p_value_matches_the_reported_tuned_score():
    """The p-value must be for the same (tuned) procedure as the score beside it."""
    features, participants = _toy_tables(signal=1.0, n_subjects=14, n_recordings=2)
    summary, _ = run_experiment(
        features, participants, "plp_vs_noplp", ["knn"], tune=True, n_permutations=8
    )
    row = summary.iloc[0]
    X, y, groups, _ = build_dataset(features, participants, "plp_vs_noplp")
    pipeline, grid = make_pipeline("knn")
    tuned = loso_cv(pipeline, X, y, groups, grid)
    assert row["balanced_accuracy"] == pytest.approx(tuned.balanced_accuracy)
    check = permutation_test(pipeline, X, y, groups, 8, grid, observed=tuned)
    assert row["p_value"] == pytest.approx(check["p_value"])
    assert row["null_ba_mean"] == pytest.approx(check["null_ba_mean"])
    assert bool(row["tuned"]) and row["rows"] == "recording"


class _SpyClassifier(ClassifierMixin, BaseEstimator):
    """Records which rows every fit and predict call saw."""

    seen: list = []

    def __init__(self, tag=0):
        self.tag = tag

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.train_ids_ = set(X[:, 0])
        return self

    def predict_proba(self, X):
        type(self).seen.append((self.train_ids_, set(X[:, 0])))
        return np.full((len(X), 2), 0.5)

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


@pytest.mark.parametrize("tuned", [False, True])
def test_no_subject_is_ever_in_both_train_and_test(tuned):
    """Feature 0 holds the subject id, so every fit/predict pair can be checked."""
    n_subjects, per_subject = 9, 3
    ids = np.repeat(np.arange(n_subjects), per_subject).astype(float)
    X = np.column_stack([ids, np.zeros_like(ids)])
    y = (ids < 4).astype(int)
    _SpyClassifier.seen = []
    loso_cv(_SpyClassifier(), X, y, ids.astype(int).astype(str), {"tag": [1, 2]} if tuned else None)
    assert _SpyClassifier.seen
    for train_ids, test_ids in _SpyClassifier.seen:
        assert not train_ids & test_ids
    # The outer test folds are exactly one subject each, and cover everyone.
    outer = [test for train, test in _SpyClassifier.seen if len(train) == n_subjects - 1]
    assert sorted(next(iter(t)) for t in outer) == list(range(n_subjects))
    assert all(len(t) == 1 for t in outer)


def test_cap_filter_and_pca_larger_than_folds():
    features, participants = _toy_tables(signal=4.0, n_subjects=12)
    features["n_channels_raw"] = np.where(features["run"] % 2 == 0, 63, 122)
    X, _, _, names = build_dataset(features, participants, "plp_vs_noplp", cap="128")
    assert len(X) == 24 and "n_channels_raw" not in names
    X64, *_ = build_dataset(features, participants, "plp_vs_noplp", cap="64")
    assert len(X64) == 24
    # PCA asking for more components than a tuning fold has rows must not crash.
    summary, _ = run_experiment(
        features, participants, "plp_vs_noplp", ["logreg"], pca=50, average_subjects=True
    )
    assert summary.iloc[0]["balanced_accuracy"] > 0.8


def test_connectivity_does_not_depend_on_epoch_or_channel_count():
    from plp_eeg.features import CONN_EPOCHS, connectivity_features

    rng = np.random.default_rng(3)
    regions = ["frontal_left", "frontal_right", "posterior_left", "posterior_right"]

    def mean_icoh(n_epochs, channels_per_region=1):
        data = rng.standard_normal((n_epochs, 4 * channels_per_region, 500))
        feats = connectivity_features(data, SFREQ, regions * channels_per_region)
        return np.nanmean(list(feats.values()))

    few = np.mean([mean_icoh(CONN_EPOCHS) for _ in range(50)])
    many = np.mean([mean_icoh(5 * CONN_EPOCHS) for _ in range(50)])
    wide = np.mean([mean_icoh(5 * CONN_EPOCHS, channels_per_region=4) for _ in range(50)])
    assert many == pytest.approx(few, rel=0.1) and wide == pytest.approx(few, rel=0.1)
    too_short = connectivity_features(rng.standard_normal((CONN_EPOCHS - 1, 4, 500)), SFREQ, regions)
    assert all(np.isnan(v) for v in too_short.values())


def test_feature_report_survives_a_feature_missing_for_one_class():
    from plp_eeg.evaluate import feature_report

    X, y, _, names = build_dataset(
        *_toy_tables(signal=4.0), "plp_vs_noplp", average_subjects=True
    )
    X = X.copy()
    X[y == 0, 2] = np.nan
    report = feature_report(X, y, names)
    assert "f2" not in set(report["feature"]) and report["q_value"].notna().all()


def test_run_experiment_outputs():
    features, participants = _toy_tables(signal=4.0)
    summary, predictions = run_experiment(
        features, participants, "plp_vs_noplp", ["logreg", "knn", "rf"], pca=3, tune=False
    )
    assert list(summary["model"]) == ["logreg", "knn", "rf"]
    assert len(predictions) == 3 * 20
    assert (summary["balanced_accuracy"] > 0.8).all()


def test_preprocessing_on_synthetic_raw(tmp_path):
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

    # One very noisy channel must be dropped, not wipe out every epoch.
    noisy = data.copy()
    noisy[names.index("P3")] *= 40
    raw_noisy = mne.io.RawArray(noisy, raw.info.copy(), verbose="ERROR")
    cleaned = preprocess_raw(raw_noisy, PreprocConfig(ica=False))
    assert "P3" not in cleaned.ch_names and len(cleaned) == 10

    # Cached epochs give back the same data, names and regions.
    from plp_eeg.preprocess import cache_path, load_epochs, save_epochs

    rec = {"subject": "7", "session": "2", "task": "EYESOPEN", "run": "3"}
    path = cache_path(tmp_path, rec)
    save_epochs(path, epochs, n_channels_raw=13)
    from plp_eeg.preprocess import cached_with, find_noisy_channels

    assert cached_with(path, PreprocConfig())
    assert not cached_with(path, PreprocConfig(ica=False))  # other settings: redo
    assert not cached_with(tmp_path / "missing.npz", PreprocConfig())
    # A stuck channel (tiny but not exactly zero) and a loud one are both caught.
    probe = rng.standard_normal((6, 2000))
    probe[1] *= 1e-6
    probe[4] *= 10
    assert list(find_noisy_channels(probe)) == [False, True, False, False, True, False]
    cached = load_epochs(path)
    assert {k: cached[k] for k in rec} == rec and cached["n_channels_raw"] == 13
    assert cached["ch_names"] == epochs.ch_names
    assert cached["regions"] == channel_regions(epochs.info)
    assert np.allclose(cached["data"], epochs.get_data(), rtol=1e-5)

    regions = dict(zip(names, channel_regions(epochs.info)))
    assert regions["Fz"] == "frontal_mid"
    assert regions["C3"] == "central_left"
    assert regions["O2"].startswith("posterior")
    table = extract_features(epochs.get_data(), 250.0, list(regions.values()))
    # 10 epochs is under the connectivity minimum, so only those columns are empty.
    empty = table.columns[table.isna().any()]
    assert table.shape[0] == 1 and all(c.startswith("icoh_") for c in empty)

# Predicting Phantom Limb Pain from Resting-State EEG

CS 184A/284A (Fall 2026) course project. We test whether resting-state EEG can
predict phantom limb pain (PLP) in amputees, using the OpenNeuro dataset
[ds006921](https://openneuro.org/datasets/ds006921/versions/1.1.1) (38 subjects,
CC0). The full proposal is in [docs/proposal.md](docs/proposal.md).

## Pipeline

1. **Preprocess** (`preprocess.py`): band-pass 1-45 Hz, resample 2400 -> 250 Hz,
   average reference, ICA to remove eye and muscle components, 2-second epochs,
   drop epochs above 150 µV peak-to-peak.
2. **Features** (`features.py`): log relative power in delta, theta, alpha and
   beta, plus peak alpha frequency. The caps have 64 or 128 channels, so
   channels are averaged into a 3x3 scalp grid (frontal/central/posterior x
   left/mid/right) from their positions: 9 regions x 5 = 45 features.
3. **Models** (`models.py`): logistic regression, kNN, SVM, random forest and a
   small PyTorch network, each behind impute -> scale -> optional PCA.
4. **Evaluation** (`evaluate.py`): leave-one-subject-out cross-validation with
   hyperparameters tuned on the training folds only. Scores are averaged per
   subject, then reported as balanced accuracy and ROC AUC, with an optional
   permutation test.

## Setup

Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pip install -e ".[nn]"   # optional: PyTorch, for the "mlp" model
pytest
```

On macOS/Linux, activate with `source .venv/bin/activate` instead.

## Usage

```powershell
# 1. Download. The full dataset is large (2400 Hz, ~7 min, 152 recordings):
#    start with a few subjects to check the pipeline.
plp download --subjects 10 15
plp download

# 2. Preprocess and build data/derivatives/features.csv
plp features                 # add --no-ica for a fast first pass
plp features --level epoch   # one row per 2 s epoch instead of per recording

# 3. Experiments (results land in results/)
plp run --task plp_vs_noplp --permutations 200
plp run --task amputee_vs_control
plp run --task plp_within_amputees --condition EYESCLOSED
plp run --task plp_vs_noplp --pca 5

# 4. Band power by group on the scalp grid
plp plot
```

| Task | Labels | Subjects |
| --- | --- | --- |
| `plp_vs_noplp` (main) | `Pain` | 13 vs 25 |
| `amputee_vs_control` | `Amputee` | 19 vs 19 |
| `plp_within_amputees` | `Pain`, amputees only | 13 vs 6 |

## Layout

```
src/plp_eeg/   package (config, data, preprocess, features, models, evaluate, plots, cli)
tests/         synthetic-data tests, no download needed
docs/          project proposal
data/          dataset and feature tables (git-ignored)
results/       CSVs and figures (git-ignored)
```

## Status

The tests cover features, cross-validation, permutation testing and
preprocessing on synthetic signals. `plp download` and `plp features` (with
and without ICA) have been run on two real subjects (10 and 15, 11
recordings); the full dataset (about 50 GB by estimate) has not been processed
and no real results exist yet.

Known points to revisit:

- Some subjects have two sessions (64 channels in one, 128 in the other), so
  recordings per subject vary.
- No bad-channel detection yet; a noisy channel makes the 150 µV epoch
  rejection drop many epochs.
- ICA muscle detection uses MNE defaults and sometimes removes many of the 20
  components; the threshold needs checking.

Not done yet: the pain-severity stretch goal
(`phenotype/pain-questionnaire_sessions.tsv`), feature-importance plots, and
channel-level topographic maps.

## Team

Casey Tianyu Zhao (data loading and preprocessing), Daisy Wang (features,
feature reduction and brain maps), Akhil Nekkanti (cross-validation, models,
experiments).

## Reference

Ramne, M., & Lendaro, E. (2026). Resting-State Theta and Alpha Oscillations in
Amputation and Phantom Limb Pain: A Pre-Registered High-Density EEG Study.
*Brain Topography*, 39(4).

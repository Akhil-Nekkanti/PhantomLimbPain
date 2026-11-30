# Predicting Phantom Limb Pain from Resting-State EEG

CS 184A/284A (Fall 2026) course project. We test whether resting-state EEG can
predict phantom limb pain (PLP) in amputees, using the OpenNeuro dataset
[ds006921](https://openneuro.org/datasets/ds006921/versions/1.1.1) (38 subjects,
CC0). The proposal is in [docs/proposal.md](docs/proposal.md).

**Result so far: no model predicts PLP better than chance.** On all 38
subjects, every model and feature set scores inside the range produced by
shuffled labels. This agrees with Ramne & Lendaro (2026), who found no group
difference in theta or alpha power on the same data.

## Pipeline

1. **Preprocess** (`preprocess.py`): band-pass 1-45 Hz, resample 2400 -> 250 Hz,
   drop flat and noisy channels, average reference, ICA to remove eye and muscle
   components, 2-second epochs, drop epochs above 150 µV peak-to-peak. Cleaned
   epochs are cached, one file per recording.
2. **Features** (`features.py`): the caps have 64 or 128 channels, so channels
   are averaged into a 3x3 scalp grid (frontal/central/posterior x
   left/mid/right) from their positions. Four feature sets, 183 features:

   | Set | Features | Count |
   | --- | --- | --- |
   | `band` | log relative power in delta, theta, alpha, beta; peak alpha frequency | 45 |
   | `asym` | right minus left band power | 12 |
   | `ratio` | theta/alpha and theta/beta | 18 |
   | `conn` | imaginary coherence between regions, in theta, alpha, beta | 108 |

3. **Models** (`models.py`): logistic regression, kNN, SVM, random forest and a
   small PyTorch network, each behind impute -> scale -> optional PCA.
4. **Evaluation** (`evaluate.py`): leave-one-subject-out cross-validation with
   hyperparameters tuned on the training folds only. Each subject's recordings
   are averaged into one row, so every subject counts once. We report balanced
   accuracy and ROC AUC, and compare them with the same procedure run on
   shuffled labels.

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
# 1. Download: 152 recordings, 65 GB. Try two subjects first.
plp download --subjects 10 15
plp download --jobs 48

# 2. Clean every recording and cache the epochs
plp preprocess --jobs 20

# 3. Build the feature table from the cache
plp features                 # one row per recording
plp features --level epoch --out data\derivatives\features_epoch.csv

# 4. Experiments (results land in results/)
plp run --task plp_vs_noplp --average-subjects --permutations 100 --jobs 20
plp compare --task plp_vs_noplp --average-subjects --jobs 20   # feature sets x PCA
plp importance --task plp_vs_noplp                              # per-feature tests
plp plot                                                        # band power by group
```

`scripts\run_all.ps1` runs steps 3 and 4 for every result below (about 75
minutes on 20 cores).

| Task | Labels | Subjects |
| --- | --- | --- |
| `plp_vs_noplp` (main) | `Pain` | 13 vs 25 |
| `amputee_vs_control` | `Amputee` | 19 vs 19 |
| `plp_within_amputees` | `Pain`, amputees only | 13 vs 6 |

## Results

All numbers are leave-one-subject-out, one row per subject, tuned inside the
training folds. "Shuffled" columns come from repeating the whole procedure,
tuning included, on permuted labels.

### PLP vs no PLP (13 vs 25 subjects), all 183 features, 100 permutations

| Model | Balanced accuracy | Shuffled mean | Shuffled 95th pct | p | ROC AUC | Shuffled mean | p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.45 | 0.48 | 0.63 | 0.57 | 0.50 | 0.48 | 0.50 |
| kNN | 0.48 | 0.48 | 0.61 | 0.55 | 0.39 | 0.46 | 0.67 |
| SVM | 0.57 | 0.48 | 0.67 | 0.27 | 0.55 | 0.46 | 0.32 |
| Random forest | 0.57 | 0.48 | 0.65 | 0.26 | 0.55 | 0.45 | 0.28 |
| MLP | 0.43 | 0.49 | 0.65 | 0.63 | 0.39 | 0.48 | 0.75 |

![Model comparison](docs/figures/plp_vs_noplp_models.png)

With band-power features only (the proposal's first experiment) the best model
is logistic regression at 0.59 balanced accuracy, p = 0.23. Predicting "no PLP"
for everyone gives 0.66 plain accuracy, which no model beats.

### Feature sets and PCA

Fifty combinations (5 feature sets, with and without PCA to 5 components, 5
models) give balanced accuracies from 0.26 to 0.65 and AUCs from 0.21 to 0.67,
centred on 0.5. No feature set or reduction helps consistently.

![Feature sets](docs/figures/compare_plp_vs_noplp.png)

### Other tasks and variants

| Experiment | Best balanced accuracy | Best AUC | Note |
| --- | --- | --- | --- |
| Amputee vs control, all features | 0.66 (kNN) | 0.63 | p = 0.05 for kNN alone; four other models at chance |
| Amputee vs control, band features | 0.68 (random forest) | 0.71 | not permutation tested |
| PLP within amputees, ratio features | 0.72 (SVM) | 0.85 | p = 0.24: shuffled mean is 0.62 with 13 vs 6 |
| PLP vs no PLP, 128-channel cap only (33 subjects) | 0.74 | 0.74 | best of 50 combinations, median 0.46 |
| PLP vs no PLP, eyes closed only | 0.62 (SVM) | 0.59 | other models 0.32-0.41 |
| PLP vs no PLP, eyes open only (33 subjects) | 0.63 (SVM) | 0.60 | |
| PLP vs no PLP, up to 4 recordings per subject as rows | 0.46 | 0.41 | |
| PLP vs no PLP, 2 s epochs as rows (25,620 epochs, untuned) | 0.63 (logistic) | 0.61 | not permutation tested |

The best cell of a large table is expected to look good by chance, so the
"best of" numbers are not evidence on their own. The one borderline result,
kNN on amputee vs control, is one test out of five models and would not
survive a correction for that.

### Single features

Mann-Whitney tests per feature with Benjamini-Hochberg correction: **0 of 183
features reach q < 0.05** in any of the three tasks. The smallest uncorrected
p-values are alpha-band imaginary coherence between central or frontal and
left posterior regions (Cohen's d about 0.7-0.9, higher in amputees), which
would be a hypothesis for a larger study, not a finding.

![Band power by group](docs/figures/region_band_power.png)

## Caveats

- **Uneven recordings.** Subjects have 1 to 13 usable recordings (median 2;
  the proposal's "about 4 per subject" is the mean, not typical). PLP subjects
  have many more than controls, which is why subjects are averaged into one
  row. The number of recordings alone separates the groups better than any EEG
  model, so it must never be used as a feature.
- **Cap type is confounded with PLP.** 64-channel recordings come almost only
  from PLP subjects (21 of 24). The region grid hides the channel count from
  the models, and the 128-cap-only run gives the same null result.
- **0.5 is not the chance level here.** Leave-one-subject-out scores on
  shuffled labels average 0.45-0.50, and for unbalanced small groups can be far
  from 0.5 in either direction (the SVM scores 0.13 on amputee vs control and
  its shuffled mean is 0.30). Results are compared with the shuffled-label
  distribution, not with 0.5.
- **Small sample.** With 13 PLP subjects the 95th percentile of shuffled
  balanced accuracy is about 0.65, so only a strong effect would be detectable.
- **Left-out recordings.** 3 of 152 recordings are skipped as whole-head
  artifact and 1 for having only 4 clean epochs. All 38 subjects remain.
- Connectivity uses one channel per region and a fixed 40 epochs, so that it
  does not depend on cap size or recording length.

## Not done yet

- True topographic brain maps at channel level (Daisy). The figure above is
  only the 3x3 region grid.
- Pain-severity analysis from `phenotype/pain-questionnaire_sessions.tsv`
  (Casey).

## Layout

```
src/plp_eeg/   package (config, data, preprocess, features, models, evaluate, plots, cli)
scripts/       run_all.ps1: reruns every reported experiment
tests/         synthetic-data tests, no download needed
docs/          proposal and README figures
data/          dataset, cached epochs and feature tables (git-ignored)
results/       CSVs and figures (git-ignored)
```

## Team

Casey Tianyu Zhao, Daisy Wang, Akhil Nekkanti.

## Reference

Ramne, M., & Lendaro, E. (2026). Resting-State Theta and Alpha Oscillations in
Amputation and Phantom Limb Pain: A Pre-Registered High-Density EEG Study.
*Brain Topography*, 39(4).

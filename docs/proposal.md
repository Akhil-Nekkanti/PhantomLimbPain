# Project Proposal for CS 184A/284A, Fall 2026

**Project Title:** Correspondence between phantom limb pain on amputees and EEG scores

**Team Members:** Casey Tianyu Zhao, Akhil Nekkanti, Daisy Wang

(This is the submitted proposal, without the template instructions. Student IDs and emails are left out of this repository.)

## 1. Project Summary

This project will use resting-state EEG from the OpenNeuro ds006921 dataset to predict whether a subject has phantom limb pain (PLP). We will describe each recording by the strength of its main brain rhythms, then compare the performance of a few standard classifiers such as logistic regression, kNN and random forest. Because the dataset is small, we will always test on people the model has never seen and check that results beat random guessing.

## 2. Problem Definition

Phantom limb pain is the sensation of pain felt in a limb when that limb has been amputated. It affects a large number of amputees but its neural mechanisms are still poorly understood and there is no objective biomarker for it; both diagnosis as well as severity rely on self-reporting. Resting-state EEG is cheap, non-invasive, and easy to collect, so if PLP leaves a detectable signature in resting brain rhythms, then that information would be useful both clinically and scientifically.

Our system's input is a subject's raw resting-state EEG recording. The output is a predicted label: PLP or no PLP. As a secondary task, we will also predict amputee vs healthy control, and as a stretch goal we will attempt to see if EEG features can track self-reported pain severity within the PLP group.

Past work has linked chronic pain to stronger theta rhythms and slower alpha rhythms. But the study that released this dataset (Ramne & Lendaro, 2026) tested those markers one at a time and found no clear link to PLP. We want to see whether an ML model that looks at many EEG features together can find something those tests missed. If not, that itself is still a useful result, and we will report it.

## 3. Proposed Technical Approach

Our proposed pipeline has four steps:

1. **Preprocessing:** Load recordings with MNE-BIDS, filter out noise, remove eye and muscle artifacts with ICA, and cut each recording into short 2-second segments.
2. **Features:** For each channel, measure the power in the delta, theta, alpha and beta bands, plus the peak alpha frequency.
3. **Reducing features:** That gives hundreds of features for only 38 subjects, so we will average channels into a few scalp regions or use PCA.
4. **Classification:** Compare logistic regression, kNN, SVM, random forest and a small neural network. With this little data, we expect the simple models to do about as well as the neural network.

We will also plot brain maps showing band power by group and which features the models rely on.

## 4. Data Sets

OpenNeuro dataset: "High Density Resting State EEG of Phantom Limb Pain and Controls" (ds006921), https://openneuro.org/datasets/ds006921/versions/1.1.1 (DOI 10.18112/openneuro.ds006921.v1.1.1, CC0 license). It contains resting-state EEG from 38 subjects across 3 groups: amputees with phantom limb pain, amputees without phantom limb pain, and pain-free healthy controls. There are 152 total recordings (about 4 per subject) with high-density EEG, along with pain questionnaire data. The data is in BIDS format, so it should load cleanly with MNE-BIDS.

| Group | Subjects |
| --- | --- |
| Amputees with PLP | 13 |
| Amputees without PLP | 6 |
| Pain-free healthy controls | 19 |
| **Total** | **38** |

This dataset has 2 properties that we have to shape our design around:

- **Small and imbalanced:** There are only 6 amputees lacking PLP so we cannot do a simple PLP vs no-PLP comparison. Therefore, our main focus will instead be PLP (13) vs no PLP (25 when adding controls to the group of amputees) and we can report the within amputee comparison (13 vs. 6) with appropriate caveats.
- **Non-independent recordings:** Each subject has multiple recordings, so if we were to split by recording we could accidentally leak the same person into both train and test sets, thus potentially inflating accuracy. As such, all splits will be done by subject.

## 5. Experiments and Evaluation

There is no fixed train/test split, so we will use **leave-one-subject-out cross-validation**: train on everyone except one person, test on that person, and repeat. All of a person's recordings stay on the same side of the split, and hyperparameters are tuned only on the training data.

We will report **balanced accuracy** (since the groups are uneven) and **ROC AUC**, compared against always guessing the largest group. A **permutation test** (shuffling the labels and retraining) will show whether a model actually beats chance.

Experiments:

1. PLP vs. no PLP (main task)
2. Amputee vs. control
3. Which features and reduction methods help most
4. Stretch goal: whether EEG features track pain scores within the PLP group

## 6. Software

**Public software (Python):** MNE-Python and MNE-BIDS for EEG processing, openneuro-py to download the data, NumPy and pandas, scikit-learn for models and cross-validation, PyTorch for the neural network, matplotlib for plots, and GitHub to share code.

**Code we will write:**

- Data loading and preprocessing scripts
- Feature extraction and reduction code
- Cross-validation and permutation testing harness
- Model training, including the small neural network
- Plotting code for brain maps and results

## 7. Milestones

**Week 9:** Download the data, build the preprocessing and feature code, and get a logistic regression baseline running with leave-one-subject-out cross-validation.

**Week 10:** Run the other models, the amputee vs. control task and the permutation tests, make the final figures, and write the report.

## 8. Individual Student Responsibilities

- **Casey:** data download, loading and preprocessing.
- **Daisy:** feature extraction, feature reduction and brain map plots.
- **Akhil:** cross-validation setup, models, experiments and results plots.

All three of us will help write the reports.

## References

- Ramne, M., & Lendaro, E. (2026). Resting-State Theta and Alpha Oscillations in Amputation and Phantom Limb Pain: A Pre-Registered High-Density EEG Study. *Brain Topography*, 39(4).

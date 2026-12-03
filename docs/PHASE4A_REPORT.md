# OceanSentinel Phase 4A report: data audit, label policy and leakage-safe baselines

Date: 2026-12-01, MSI laptop (CPU only for all training). Results are **Orcasound-Lab-specific** and come from
**train and val only**; test embeddings were never loaded. Measured outputs:
`outputs/reports/phase4a/phase4a_results.json`, `figures/*.png`, `data/processed/eligibility/`,
`outputs/experiments/*p4a_*` (9 tracked runs per execution; 45 run records across the 5 development
executions, the last one being final), `outputs/models/phase4a/*.joblib`.

## A. Phase 0-3 integration
Reused: Phase 1 `recordings.csv` (splits, groups, days), Phase 2 window manifests (`train_5s`, `train_ast`) and
label statuses, Phase 3 HDF5 stores (`data/embeddings/<backbone>/<split>.h5`, metadata columns, extra layers) via
`embed.analysis.load`, `utils.tracking.ExperimentRun`, `utils.storage`, `scripts/_common.py`. New:
`configs/training.yaml`; `src/oceansentinel/train/{eligibility,data,baselines,leakage}.py`;
`scripts/phase4a_run.py`, `scripts/phase4a_summary.py`; `docs/training/{LABEL_POLICY,EVALUATION_STRATEGY}.md`;
`tests/test_phase4a.py`. No Phase 0-3 code, manifests, splits or embeddings were modified.

## B. Dataset audit (Perch / PANNs: 5 s windows; AST: 10.24 s windows)
Alignment: for all three backbones every HDF5 row matches its manifest window (recording, times, labels,
status, split, group), every manifest window has exactly one embedding (Perch/PANNs 12,107; AST 5,844),
0 duplicates, 0 missing, no group in more than one split: **all_aligned = true**.

| Split (Perch) | windows | recordings | groups | positive | negative | partial | uncertain | weak | unannotated |
|---|---|---|---|---|---|---|---|---|---|
| train | 5,997 | 54 | 22 | 2,188 | 598 | 124 | 60 | 1,439 | 1,588 |
| val | 1,608 | 26 | 7 | 236 | 304 | 21 | 0 | 360 | 687 |
| test | 1,847 | 23 | 8 | 712 | 257 | 44 | 3 | 240 | 591 |
| unknown_eval | 743 | 2 | 2 | (sperm whale, unverified) |
| unlabeled | 1,912 | 8 | 8 | (MBARI) |

Days: SRKW only 2017-09-27 and 2019-07-05 (both in every split); humpback one day per split (train 2021-10-28,
val 2021-10-03, test 2021-10-26); vessels 2017-08-29/30/31. Site: orcasound_lab for all supervised data.

## C. Training eligibility (label policy lp1.0, docs/training/LABEL_POLICY.md)
Trainable examples per task (Perch windows; train / val):
* **srkw_detection**: 880 positive / 598 negative (train), 205 / 304 (val). Excluded in train: 39 partial,
  67 uncertain, 4,413 not applicable. Positives come from only **3 groups** in train and 3 in val.
* **call_species**: 1,297 humpback + 726 SRKW call windows (train, after excluding 235 uncertain-touching
  windows), 31 + 205 (val). Humpback: **1 group** in train, 1 in val.
* **vessel_recording**: 12 vessel vs 42 other recordings (train), 3 vs 23 (val); negatives are weak.
* **humpback_detection: not supported** (no verified humpback negatives).

## D. Leakage analysis (dev data)

| | Perch | AST | PANNs |
|---|---|---|---|
| Recording-ID probe accuracy (54 recordings, chance 0.019) | **0.978** | 0.965 | 0.952 |
| Mean cosine, same recording | 0.240 | 0.247 | 0.160 |
| same group, other recording | 0.088 | 0.056 | 0.031 |
| other group, same day | 0.168 | 0.128 | 0.075 |
| other day | -0.043 | -0.037 | -0.012 |
| SRKW random-window CV vs grouped CV, PR-AUC | 0.993 vs 0.990 | 0.998 vs 0.995 | 0.984 vs 0.924 |
| macro-F1 inflation from random splitting | +0.022 | +0.049 | +0.113 |
| SRKW leave-one-day-out PR-AUC (held-out 2017 / 2019) | 0.952 / 0.976 | 0.963 / 0.982 | 0.816 / 0.859 |

Findings: all embeddings identify their recording almost perfectly and carry a day signature (same-day pairs
are clearly more similar than other-day pairs), so window-random splitting inflates scores (most for PANNs).
SRKW detection still transfers across the two available days for Perch and AST, which is the strongest
generalisation evidence this dataset allows. Train-CV scores (PR-AUC ~0.99) are clearly higher than val
(~0.90-0.92): train folds share days and streams, val is a different set of sessions.

## E. Evaluation design (docs/training/EVALUATION_STRATEGY.md)
Grouped 5-fold CV on train for selection and thresholds, a single evaluation on val, group-level bootstrap.
call_species could not be cross-validated (1 humpback group) and used a pre-registered default (logistic
regression, C = 0.1, balanced, threshold 0.5).

## F-H. Baselines (val, selected per backbone by train grouped CV)

| Backbone | Task | Selected | Thr | Val macro-F1 [95 % group CI] | Val PR-AUC [CI] | ROC-AUC | Val confusion [[TN,FP],[FN,TP]] |
|---|---|---|---|---|---|---|---|
| **Perch** | srkw_detection | LogReg C=1, balanced | 0.37 | **0.854** [0.774, 0.896] | 0.899 [0.699, 0.970] | 0.888 | [[295, 9], [59, 146]] |
| AST | srkw_detection | LogReg C=1, balanced | 0.18 | 0.820 [0.476, 0.847] | **0.919** [0.330, 0.956] | 0.893 | [[91, 23], [20, 106]] |
| PANNs | srkw_detection | LogReg C=0.01, balanced | 0.16 | 0.750 [0.588, 0.880] | 0.851 [0.255, 0.938] | 0.855 | [[215, 89], [37, 168]] |
| Perch | call_species | default LogReg | 0.50 | 1.000 (no CI: 1 humpback group) | 1.000 | 1.000 | [[205, 0], [0, 31]] |
| AST | call_species | default LogReg | 0.50 | 0.919 (no CI) | 0.944 | 0.990 | [[125, 1], [4, 15]] |
| PANNs | call_species | default LogReg | 0.50 | 0.722 (no CI) | 0.635 | 0.881 | [[195, 10], [17, 14]] |
| Perch | vessel_recording | Linear SVM C=0.001 | 0.72 | 1.000 [1.0, 1.0] | 1.000 | 1.000 | [[23, 0], [0, 3]] |
| AST | vessel_recording | Linear SVM C=0.001 | 0.61 | 0.917 [0.663, 1.0] | 0.806 | 0.971 | [[22, 1], [0, 3]] |
| PANNs | vessel_recording | LogReg C=0.01 | 0.71 | 0.917 [0.663, 1.0] | 0.917 | 0.986 | [[22, 1], [0, 3]] |

Paired comparisons (val, group bootstrap of the PR-AUC difference): Perch - PANNs on SRKW +0.048 [0.029, 0.444];
on call_species +0.365 [0.005, 0.473]; on vessels +0.083 [0.0, 0.25]; Perch - AST on vessels +0.194 [0.0, 0.583].
Perch vs AST on windows is not paired (different window lengths).

Error analysis (val): Perch SRKW misses 59 of 205 call windows, spread over all overlap levels (15/24 with
< 1 s overlap, 24/110 with 1-2 s, 20/71 with >= 2 s) and concentrated in a few Round2 chunks (e.g.
`1562337136_001b`: 12 errors in 24 windows); only 9 false positives. AST and PANNs both flag the same Pod.Cast
recording (`OS_9_27_2017_10_28_00__0001`) as vessel-like, a plausible unlabelled vessel inside a weak negative.
AST call_species errors are all in the single val humpback recording.

## I. Metrics and calibration
Per-class precision/recall, balanced accuracy, ROC-AUC, PR-AUC, ECE and Brier for every run are in
`phase4a_results.json`; PR curves, val confusion matrices and reliability diagrams in `figures/`. Calibration
(val ECE): Perch SRKW 0.119, AST 0.121, PANNs 0.072; linear-SVM scores are not probabilities (no ECE).

## J. Statistical uncertainty
Intervals are group bootstraps over 4-7 val groups (SRKW positives: 3 groups), so they are wide; Perch and AST
SRKW intervals overlap substantially. call_species has **no** interval (one humpback day) and its val numbers
measure one day only. Vessel intervals rest on 2 positive groups. None of these supports precise claims.

## K. Thresholds
Max-F1 on train out-of-fold scores in [0.05, 0.95]: Perch SRKW 0.37 (per-fold optima 0.37, 0.50, 0.06: unstable),
AST 0.18, PANNs 0.16; vessels 0.61-0.72. On val the 0.5 threshold gives nearly the same Perch F1 (0.853 vs 0.854)
and a higher AST F1 (0.850 vs 0.820), so threshold tuning on this little data is not reliable; Phase 4B should fix
thresholds by a pre-registered rule (e.g. 0.5 or a target recall) and report sensitivity.

## L. Controlled experiments
* Class weighting: balanced vs none changed SRKW CV PR-AUC by <= 0.004 for every backbone (weights kept for
  stability; no oversampling, which would duplicate correlated windows).
* Regularisation: C in {0.01, 0.1, 1}: differences <= 0.006 PR-AUC for Perch/AST; PANNs prefers C = 0.01.
* Model family: linear SVM and small MLPs (64/256 units, dropout 0.3, weight decay, group-held-out early
  stopping) never beat logistic regression by more than the 0.005 tie margin on SRKW; the first selection rule
  (pure maximum) picked an MLP whose out-of-fold scores were over-confident (threshold 0.99) and gave lower val
  F1 (0.827), which is why the simplicity tie-break was adopted.
* Selection fix verified: Perch SRKW val F1 0.827 (MLP, thr 0.99) -> 0.854 (LogReg, thr 0.37).

## M. Testing
Full suite (`.venv`): **222 passed, 2 skipped** (symlink test; Perch SavedModel test needs the TF env), 0 failed.
New Phase 4A tests (19) cover eligibility rules for every class, uncertain/unannotated exclusion, weak bags,
unknown/unlabelled handling, test-set isolation, grouped folds, classifier training (LogReg/SVM/MLP), MLP early
stopping and seeded reproducibility, class weights, threshold selection, metrics, group bootstrap, selection
reproducibility and the no-CV fallback, HDF5/manifest audit incl. a detected split mismatch, and experiment logging.
Bugs found and fixed: bootstrap replicates lacking a class produced spurious 0 PR-AUC (now skipped); a confirmed
call touching a `?` region had been excluded from positives (now kept positive; still never a negative);
over-confident MLP threshold (tie-break + threshold range); call_species CV was meaningless (now explicit fallback).

## N. Storage
Budgeted project storage **3.05 GiB of 10 GiB** (datasets 1.94 GiB, checkpoints 1.01 GiB, embeddings 98 MB,
Phase 4A outputs < 1 MB: models 400 KB, eligibility 88 KB). Environments 6.57 GiB, reported separately.

## O. Limitations
* SRKW positives come from 3 train and 3 val sessions on 2 days; humpback is one day per split; vessels have weak
  negatives and 2 val positive groups. Everything is single-site.
* The near-perfect Perch call_species and vessel results are likely helped by recording-chain differences
  (humpback/vessel files are 44.1 kHz from 2017/2021 vs 20 kHz Pod.Cast), not only acoustic content.
* Train-CV is optimistic (shared days); val is the more honest estimate but small.

## P. Phase 4B readiness and recommendation
Most promising baseline: **Perch embedding + balanced logistic regression** (best val macro-F1 on SRKW,
cross-day PR-AUC 0.95-0.98, strongest paired advantage over PANNs; AST is statistically tied on SRKW PR-AUC and
remains the challenger). PANNs can be dropped. Phase 4B should prioritise:
1. A pre-registered threshold rule and threshold-sensitivity reporting (current optima are unstable).
2. Day-level evaluation (leave-one-day-out) alongside group CV for SRKW.
3. Partial-window policy experiment (weighted inclusion using stored overlap).
4. Recording-level MIL / attention pooling for vessels, with a confound check (does a probe trained only on
   recording-chain features match it?).
5. Window-length-matched Perch vs AST comparison (e.g. pooling Perch over 10 s) to allow paired tests.
6. Acquiring more independent humpback days and verified negatives before claiming humpback detection.

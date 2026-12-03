# OceanSentinel Phase 4B report: controlled SRKW optimisation and robustness

Date: 2026-12-01, MSI laptop, CPU only (frozen embeddings). All results are **Orcasound-Lab-specific**, from
**train (selection) and val (one final evaluation)**; test embeddings were never loaded. Outputs:
`outputs/reports/phase4b/phase4b_results.json`, `figures/`, `outputs/models/phase4b/*_srkw_selected.joblib`,
`outputs/experiments/*p4b_*`, protocol `docs/training/OPTIMIZATION_PROTOCOL.md` + `configs/phase4b.yaml`.

**Headline: no change beat the Phase 4A configuration by the pre-registered margin. Perch + standardised,
balanced L2 logistic regression (C = 1) remains the SRKW classifier; Phase 4B adds a stable threshold (0.5) and
temperature calibration. AST is not distinguishable from Perch on this data.**

## A. Optimisation protocol
Written before any experiment (see protocol file): train-only grouped CV (5 folds x fold seeds 1337/2024/7),
primary metric OOF PR-AUC, adoption only if the gain exceeds max(0.005, SD of paired per-seed differences),
ties to the simplest family, val used once at the end, fixed Optuna budget/space, threshold and calibration
rules fixed in advance.

**Deviations / fixes (no protocol change):** (1) scikit-learn 1.9 deprecates `penalty`; passing `penalty='l1'`
silently fitted L2. Found by a unit test before any reported run; the model now passes `l1_ratio` (verified: L1
zeroes 39/40 coefficients on a toy problem). (2) Platt-calibrated linear SVM crashed because an inner grouped
split had no positives; it now uses class-stratified grouped inner splits. Both fixes were made before the final
run; all reported numbers come from that run.
**Limitation discovered:** with only 3 positive and 10 negative train groups, the three fold seeds produce almost
the same partitions (per-seed PR-AUC 0.9902/0.9902/0.9903), so the repeated-CV spread is not an informative
variance estimate; the 0.005 margin therefore dominated every decision.

## B-D. SRKW optimisation results (train grouped-CV OOF PR-AUC, mean of 3 fold seeds)

| Factor | Perch | AST | Adopted? |
|---|---|---|---|
| Reference (std scaler, L2, C=1, balanced) | **0.9903** | **0.9957** | - |
| Scaling none / robust | 0.9913 / 0.9903 | 0.9956 / 0.9950 | no (<= +0.0011) |
| Class weight none | 0.9901 | 0.9954 | no |
| L2 C 0.01 / 0.1 / 10 | 0.9899 / 0.9897 / 0.9799 | 0.9943 / 0.9952 / 0.9919 | no |
| L1 C 0.1 / 1 | 0.9891 / 0.9881 | 0.9860 / 0.9920 | no |
| Elastic net (l1_ratio 0.5, C 1) | 0.9904 | 0.9933 | no |
| Linear SVM + Platt | 0.9877 | 0.9790 | no |
| Ridge / shrinkage LDA | 0.9763 / 0.9343 | 0.9966 / 0.9730 | no (AST ridge +0.0009) |
| MLP 64 / 128 / 256 (1 layer), 128x2 | 0.9908 / 0.9911 / 0.9911 / 0.9912 | 0.9957 / 0.9955 / 0.9953 / 0.9947 | no (<= +0.001) |
| Partial windows, weight 0.5 x coverage | 0.9866 | 0.9956 | no (worse for Perch) |
| Partial windows, weight 0.5 x overlap/0.5 | 0.9851 | 0.9955 | no |
| Optuna best (30 trials) | 0.9915 (elastic net, C 0.053, unscaled) | 0.9959 (L2, C 5.5, unscaled) | no (+0.0012 / +0.0002) |

Train OOF macro-F1 at 0.5 is less stable than PR-AUC: MLPs score PR-AUC as well as logistic regression but
macro-F1 0.84-0.87 vs 0.936 (Perch), i.e. their probabilities are less well placed around 0.5.

**Final val (single evaluation, 3 positive / 4 negative groups; 95 % group-bootstrap CI):**

| | PR-AUC | ROC-AUC | Macro-F1 | Precision | Recall | Specificity | FPR | Brier | ECE | Confusion [[TN,FP],[FN,TP]] |
|---|---|---|---|---|---|---|---|---|---|---|
| Perch 4A (thr 0.37, raw) | 0.899 [0.699, 0.970] | 0.888 | 0.852 [0.774, 0.896] | 0.936 | 0.712 | 0.967 | 0.033 | 0.121 | 0.119 | [[294, 10], [59, 146]] |
| **Perch 4B (thr 0.5, temperature)** | 0.899 [0.699, 0.970] | 0.888 | 0.853 [0.722, 0.882] | 0.960 | 0.698 | 0.980 | 0.020 | 0.116 | 0.100 | [[298, 6], [62, 143]] |
| AST 4A (thr 0.18, raw) | 0.919 [0.330, 0.956] | 0.893 | 0.820 [0.476, 0.847] | 0.822 | 0.841 | 0.798 | 0.202 | 0.134 | 0.121 | [[91, 23], [20, 106]] |
| AST 4B (thr 0.5, isotonic) | 0.855 [0.270, 0.912] | 0.865 | 0.824 [0.444, 0.865] | 0.813 | 0.865 | 0.781 | 0.219 | 0.155 | 0.160 | [[89, 25], [17, 109]] |

Paired val PR-AUC difference 4B - 4A: Perch 0.000 [-0.001, 0.000] (temperature scaling is monotone);
AST -0.063 [-0.186, -0.025]. The AST loss comes entirely from the protocol's calibration choice (isotonic won
on cross-fitted train Brier, 0.059 vs Platt 0.063, but it creates ties and did not transfer to val). The
uncalibrated AST model at 0.5 gives val macro-F1 0.850; it is reported, not adopted, to respect the protocol.

## E. Window-duration-matched Perch vs AST
Unit = AST 10.24 s window (AST label status); Perch = mean of its 5 s embeddings inside the window (2-4 per
window); same classifier. Train CV PR-AUC: AST 0.996, pooled Perch 0.987. Val: AST 0.919 [0.330, 0.956], pooled
Perch 0.852 [0.643, 0.936]; paired difference Perch - AST -0.067 [-0.086, +0.313]. **No meaningful winner**:
the interval covers zero and both sides. Mean-pooling also costs Perch calibration (val macro-F1 at 0.5 0.68).

## F-H. Partial windows, scaling, model families
Partial windows (39 Perch / 9 AST train windows) never helped and reduced Perch PR-AUC by 0.004-0.005; they stay
excluded. Scaling has no measurable effect (<= 0.0011). Logistic regression is not beaten by SVM, ridge, LDA or
MLP beyond the margin; MLP gains (<= 0.001) are not consistent enough to justify the extra capacity.

## I. Threshold sensitivity (train OOF, Perch)
Per-fold optimal thresholds range 0.06-0.50 (range 0.44 > 0.15 rule) -> **threshold 0.5**. The F1 curve is flat
between ~0.3 and ~0.6 (figure `perch_threshold_calibration.png`): 0.5 -> P 0.953 / R 0.942 / F1 0.936 /
FPR 0.069; OOF-max-F1 0.374 -> F1 0.942; recall >= 0.90 policy -> 0.862 (P 0.983, FPR 0.023); precision >= 0.95
policy -> 0.349. AST fold optima 0.18-0.50 -> also 0.5.

## J. Calibration (cross-fitted on train OOF; then val)
Perch: Brier none 0.0460, temperature **0.0457**, Platt 0.0517, isotonic 0.0591 -> temperature; val Brier
0.121 -> 0.116, ECE 0.119 -> 0.100. AST: isotonic 0.0588 < Platt 0.0630 < none 0.0705 -> isotonic (protocol);
val got worse (Brier 0.134 -> 0.155). Calibration fitted on train sessions transfers poorly to new sessions;
val ECE (~0.10-0.16) is much worse than train OOF ECE (~0.02-0.06).

## K. Recording-identity confound analysis (train, grouped CV PR-AUC)

| | Perch | AST |
|---|---|---|
| Chance (positive rate) | 0.595 | 0.713 |
| Metadata only (day, archive, channel method, rate) | 0.681 | 0.808 |
| Loudness only (window RMS, peak) | 0.676 | 0.760 |
| Embedding (reference) | **0.990** | **0.996** |
| Recording-centred embedding | 0.871 | 0.914 |
| Random-window CV minus grouped CV (macro-F1) | +0.018 | +0.037 |
| OOF-score variance explained by recording (negatives / positives) | 0.28 / 0.14 | 0.45 / 0.22 |

Label prevalence differs strongly by day (2017-09-27: 18 % SRKW windows; 2019-07-05: 69 %), so metadata alone is
above chance. Embeddings are far above metadata and loudness, so most performance is not explained by the
recording chain. Removing each recording's mean embedding costs 0.08-0.12 PR-AUC; part of that is legitimate
(recordings full of calls have call-like means), so the exact confound share cannot be separated. Recording
identity still explains 14-45 % of within-class score variance: the classifier is **not** free of recording
effects.

## L. Cross-day evaluation (dev, leave-one-day-out, threshold 0.5)
Perch: held-out 2017-09-27 (12 groups) PR-AUC 0.952, F1 0.953, FPR 0.024; held-out 2019-07-05 (2 groups, trained
on 378 windows) PR-AUC 0.976, F1 0.889, FPR 0.112. AST: 0.963 / 0.932 and 0.982 / 0.822. Selected = reference,
so identical. Two days cannot establish robust temporal generalisation.

## M. Vessel (recording level, weak negatives)
Perch: embedding mean / median CV PR-AUC 0.992 / 0.994, naive MIL mean / max / top-10 % 0.979 / 0.982 / 0.994;
val PR-AUC 1.0 for all (3 vessel vs 23 other recordings). AST: 0.939-0.988, val 0.806. **But a recording-chain-
only model (sample rate, channels, year) reaches CV PR-AUC 1.0 and val 1.0**: vessel recordings are the only 2017
stereo 44.1 kHz files. Vessel "detection" here is indistinguishable from recording-chain identification; no
robust vessel-detection claim is possible. Attention MIL was not built (54 train bags).

## N. Humpback
No search (one humpback group per split). Val call_species: Perch embedding 1.0, AST 0.919 macro-F1 - and a
**sample-rate-only** model also scores 1.0 (humpback 44.1 kHz vs SRKW 20 kHz). These numbers say nothing about
humpback-call recognition. More independent humpback days with verified negatives are required.

## O. Ablations
Each factor was changed alone against the same reference and the same 15 folds (table B-D). Threshold 0.5 vs
OOF-selected (I), Perch vs AST (B-D, E), window-matched comparison (E), partial windows (F).

## P. Statistical uncertainty
Val intervals are bootstraps over 7 groups (3 positive); AST intervals span 0.27-0.96 PR-AUC. Cross-fold PR-AUC
SD: Perch 0.005, AST 0.002 (over scored folds). Optuna top-5 trials differ by <= 0.0001 PR-AUC and keep their rank
across fold seeds: the objective surface is flat, so further search would only fit noise.

## Q. Testing
Full suite **244 passed, 2 skipped** (symlink; Perch SavedModel test runs in `.venv-tf`), 0 failed. 22 new Phase
4B tests: partial weights, confirmed-only scoring with identical evaluation sets, all model families, scaler fitted
on training rows only, zero-weight rows dropped, adoption rule, threshold policies, four calibrators, out-of-group
cross-fitted calibration, reproducible Optuna, recording-centring and confound utilities, recording-level
aggregation, test isolation. Bugs found by tests: the L1 penalty issue (A) and a wrongly generated calibration test
(fixed: labels must be drawn from the true probabilities).

## R. Storage
Budgeted project storage 3.05 GiB of 10 GiB (Phase 4B added 68 KB models + 372 KB reports). Environments
6.59 GiB (Optuna added ~20 MB), reported separately.

## S. Limitations
Single site; SRKW positives from 3 train and 3 val sessions on 2 days; near-identical repeated folds; vessel and
humpback tasks confounded with recording chain; calibration does not transfer across sessions; embeddings retain
recording identity.

## T. Phase 4C readiness
Fine-tuning is **not justified yet** for these data: frozen Perch already reaches train-CV PR-AUC 0.99, every
extra degree of freedom (MLP, Optuna) failed to improve generalisation measurably, and val/test contain only 3-4
positive sessions, so a fine-tuned model could not be shown to be better and would more easily learn recording
signatures. If Phase 4C proceeds, investigate **Perch first** (light adaptation: last block or a small adapter,
strong regularisation, group-held-out early stopping) and treat AST as the comparison. The higher-value next step is
more independent data: additional SRKW days/sites, verified negatives, more humpback days and vessel recordings
from other recording chains.

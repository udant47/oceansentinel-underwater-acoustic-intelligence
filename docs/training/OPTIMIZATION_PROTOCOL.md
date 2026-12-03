# Phase 4B optimization protocol (pre-registered 2026-12-01, before any Phase 4B experiment ran)

Machine-readable copy: `configs/phase4b.yaml`. Changes after this point are listed in the "Deviations"
section of `docs/PHASE4B_REPORT.md` with their reason.

1. **Primary task**: `srkw_detection` (label policy lp1.0). **Primary backbone**: Perch 2.0 `embedding`.
   **Challenger**: AST `pooler`. PANNs is not optimised.
2. **Selection data**: train split only. Grouped `StratifiedGroupKFold` (5 folds) repeated with three fold
   seeds (1337, 2024, 7); every configuration is scored on the same 15 folds. Val is **not** used for
   selection; it is used once, at the end, for (a) the Phase 4A baseline and (b) the selected configuration,
   plus reporting of the pre-declared ablation variants. Test is never loaded.
3. **Primary metric**: out-of-fold PR-AUC on train (mean over the 3 fold seeds). **Secondary**: macro-F1,
   recall, precision, specificity, false-positive rate at the pre-registered threshold; Brier and ECE;
   leave-one-day-out PR-AUC on dev data (supplementary only: two days).
4. **Adoption rule (stopping criterion)**: a change is adopted only if its mean OOF PR-AUC exceeds the
   reference by more than max(0.005, 1 standard deviation of the paired per-seed differences). Otherwise the
   simpler configuration is kept. Ties go to the simpler family (logistic regression < linear SVM < ridge/LDA <
   MLP).
5. **Ablations (one factor at a time, reference = Phase 4A Perch config: StandardScaler + L2 logistic
   regression, C = 1, balanced)**: scaling {none, standard, robust}; class weight {balanced, none}; penalty
   {L2 C in 0.01/0.1/1/10, L1 C in 0.1/1, elastic-net l1_ratio 0.5 C = 1}; family {linear SVM + Platt
   (inner grouped split), ridge, shrinkage LDA, MLP 64/128/256 x 1-2 layers}; partial windows {exclude,
   include with weight = 0.5 x event_coverage, include with weight = min(1, max_overlap_s / 0.5) x 0.5}.
   Partial windows are only ever added to *training folds*; all scores are computed on the unchanged confirmed
   examples. Gradient boosting is not run (1.5 k samples, 1,536 dimensions, 3 positive groups: high overfitting
   risk, no justification).
6. **Hyperparameter search**: Optuna TPE, 30 trials per backbone, seed 42, objective = mean OOF PR-AUC on fold
   seed 1337 only; the top 5 trials are re-scored on fold seeds 2024 and 7 to check rank stability. Search space
   fixed in advance: logistic regression (C 1e-3..10 log, penalty L2/elastic-net, l1_ratio 0.1..0.9, scaler
   none/standard) and MLP (hidden 64/128/256, layers 1-2, dropout 0.1..0.5, weight decay 1e-4..1e-2 log).
   The search space is not changed after seeing results.
7. **Threshold policy**: the deployed threshold is **0.5** on calibrated probabilities unless the
   OOF-F1-optimal threshold is stable (range of per-fold optima <= 0.15), in which case that threshold is used.
   Target-recall (0.90) and precision-oriented (precision >= 0.95) thresholds are computed on train OOF scores
   and reported as sensitivity analyses only.
8. **Calibration**: candidates uncalibrated, temperature scaling, Platt scaling, isotonic; all fitted on train
   OOF predictions, compared on train OOF (cross-fitted) and reported on val. Isotonic is adopted only if it
   beats Platt on cross-fitted Brier, given the small number of groups.
9. **Confound analysis** (diagnostic only; recording identifiers are never classifier features): metadata-only
   baseline (day, archive, channel method), window-level loudness-only baseline (RMS/peak dBFS),
   per-recording mean-centering ablation, variance of OOF scores explained by recording, random-window vs
   grouped CV gap.
10. **Fair Perch vs AST comparison**: on the AST 10.24 s windows, Perch embeddings of the 5 s windows that lie
    inside each AST window are mean-pooled; both backbones are then evaluated on identical windows and groups,
    with a paired group bootstrap of the val PR-AUC difference.
11. **Vessel** (recording level, weak negatives): mean vs median embedding pooling, naive MIL with mean/max/
    top-10 % aggregation of window scores, plus a recording-chain-only baseline (sample rate, channels, year,
    mean level). No window labels or boundaries. **Humpback**: no search; only the 4A default plus a
    recording-chain baseline to quantify confounding.
12. **Uncertainty**: group bootstrap (2,000) on val; paired bootstrap for model comparisons; per-fold and
    per-seed spread for CV results.
13. **Seeds**: fold seeds 1337/2024/7, model seed 0, Optuna seed 42, bootstrap seed 7.

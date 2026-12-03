# Phase 10D: Metric Reproducibility Audit

Date: 2026-12-03. Produced by `scripts/phase10_audit.py --stage metrics` from saved embeddings, frozen
models, saved predictions and the annotation manifest. Nothing was retrained or tuned. Evidence:
`outputs/reports/phase10/metric_reproduction.json`.

"Reproduced" means recomputed in Phase 10 from inputs (embeddings, labels, saved predictions) and equal to the
reported value, within 1e-3 for rounded report values; most match exactly.

## 1. Consolidated table

| Component | Metric | Validation | Test | Source | Reproduced? |
|---|---|---|---|---|---|
| SRKW classifier (Perch + LR, T = 1.60) | PR-AUC | 0.899 | 0.918 | 4B `final_val`; 5 `final_test` | yes (val and test) |
| | ROC-AUC | 0.888 | 0.919 | same | yes |
| | Macro F1 (threshold 0.5) | 0.853 | 0.860 | same | yes |
| | Precision (SRKW) | 0.960 | 0.849 | same | yes |
| | Recall (SRKW) | 0.698 | 0.841 | same | yes |
| | FPR | 0.020 | 0.121 | same | yes |
| | ECE (10 bins) | 0.100 | 0.080 | same | yes |
| | Brier | 0.116 | 0.108 | same | yes |
| Open set (kNN-1 ≥ 0.640): humpback calls vs known windows | AUROC | - | 0.955 | 5 `final_test.openset_original_chain` | yes |
| | AUPR (unknown) | - | 0.945 | same | yes |
| | Unknown recall | - | 0.858 | same | yes |
| | Known false rejection | - | 0.088 | same | yes |
| SRKW events, bouts (IoU 0.3) | Precision / recall / F1 | 0.784 / 0.439 / 0.563 | 0.488 / 0.377 / 0.426 | 6 `grid.chosen`, `final_test` | yes (TP/FP/FN identical at IoU 0.1, 0.3, 0.5) |
| | F1 at IoU 0.1 / 0.5 | 0.660 / 0.330 | 0.574 / 0.170 | same | yes |
| | FP per annotated hour | 21.4 | 61.7 | same | yes |
| | Mean IoU of matches | 0.524 | 0.494 | same | yes |
| Anomaly (kNN-20, extended background) | Primary (mean of 2 AUROCs) | 0.942 | 0.893 | 7 `grid.selected`, `final_test.perch` | yes (val from saved scores; test by re-fitting the frozen detector) |
| | AUROC SRKW vs background | 0.895 | 0.909 | same | yes |
| | AUROC humpback call vs gap | 0.988 | 0.877 | same | yes |
| | Background flag rate at threshold | 0.026 | 0.121 | 7 thresholds / final_test | yes |
| XAI (local-mean occlusion, 48 windows / 18 recordings, val+test examples) | Median p after deleting top 12.5 % | 0.019 | | 8 audit | yes |
| | Median p after random 12.5 % | 0.971 | | same | yes |
| | Mean paired drop vs random | 0.744 (CI 0.64-0.80) | | same | yes (CI from Phase 8, not recomputed) |

## 2. Classification detail (deployed SRKW vs not-SRKW head)

"Not-SRKW" is SRKW-free Pod.Cast time (verified negative for SRKW calls only), not one species. Windows:
train_5s (5 s / 2.5 s hop), lp1.0 policy, partial-overlap windows excluded.

| | Validation | Test |
|---|---|---|
| Windows (SRKW / not-SRKW) | 509 (205 / 304) | 464 (207 / 257) |
| Recordings / groups | 22 / 4 | 20 / 5 |
| Accuracy | 0.866 | 0.862 |
| Macro precision / recall / F1 | 0.894 / 0.839 / 0.853 | 0.861 / 0.860 / 0.860 |
| Precision / recall, SRKW | 0.960 / 0.698 | 0.849 / 0.841 |
| Precision / recall, not-SRKW | 0.828 / 0.980 | 0.873 / 0.879 |
| Confusion [TN, FP, FN, TP] | [298, 6, 62, 143] | [226, 31, 33, 174] |
| ROC-AUC / PR-AUC | 0.888 / 0.899 | 0.919 / 0.918 |
| ECE (10 bins) / Brier | 0.100 / 0.116 | 0.080 / 0.108 |

## 3. What these metrics do and do not establish

* **Classification:** windows from 2 SRKW days, one site; the CIs in Phase 4B/5 are wide (few groups).
* **Open set:** "unknown" means humpback calls, one recording and one day per split. The reported number uses
  the original recording chain; the chain-matched variant (0.942) is in the Phase 5 report.
* **Events:** event ground truth is the verified Pod.Cast SRKW call annotations merged into bouts (gap 2 s),
  0.34-0.37 annotated hours per split. Weak recording labels (vessels, sperm whale, MBARI) are **never** used
  for event metrics. False alarms on humpback and vessel recordings are "presumed" (those recordings were never
  checked for SRKW).
* **Anomaly:** AUROCs measure separation of verified calls from background and do not identify a species. Test
  background flags 12 % against 2.6 % on validation: the threshold does not transfer across days.
* **XAI:** deletion shows that the cells occlusion ranks highest really drive the score, within the 0-25 %
  masking range. It is not biological causation.

## 4. Not independently re-verified in Phase 10

* Phase 3/4A backbone benchmark numbers (Perch vs PANNs vs AST probes) and Phase 4B Optuna and ablation
  results: their saved JSONs were read, not recomputed.
* Phase 8 AST Integrated Gradients completeness, randomisation and stability values (recorded in
  `phase8_results.json`, not recomputed).
* Bootstrap confidence intervals of Phases 4B-8 (stochastic resampling, not rerun).

No discrepancy was found in any metric that was recomputed.
